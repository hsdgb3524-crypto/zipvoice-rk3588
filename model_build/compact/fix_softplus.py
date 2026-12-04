"""把不支持的 Where/Equal 溢出保护改写成 NPU 友好的数值稳定 softplus。

原结构（80 组）:
    u   = x - 4
    sp  = Log(1 + Exp(u))            # u 大时溢出成 inf
    out = Where(Equal(sp, inf), u, sp)

改写为:
    out = Relu(u) + Log(1 + Exp(-Abs(u)))   # 等价于 softplus(u)，永不溢出

涉及的 Exp/Log/Abs/Neg/Relu/Add 均已实测由 NPU 原生支持；
Where/Equal/Max/Min 实测会回退到 CPU。

顺带把 time_embed 里 Max(0, x) 换成 Relu(x)。

用法: python fix_softplus.py <in.onnx> <out.onnx> [TA]
"""
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

SRC = sys.argv[1]
DST = sys.argv[2]
TA = int(sys.argv[3]) if len(sys.argv) > 3 else 200

m = onnx.load(SRC)
g = m.graph
inits = {i.name: i for i in g.initializer}


def get_const(name):
    return numpy_helper.to_array(inits[name]) if name in inits else None


def is_inf_const(name):
    a = get_const(name)
    return a is not None and a.dtype.kind == "f" and bool(np.isinf(a).any())


def is_zero_const(name):
    a = get_const(name)
    return a is not None and a.dtype.kind == "f" and a.size <= 8 and bool((a == 0).all())


def add_const(graph, name, arr):
    if name not in {i.name for i in graph.initializer}:
        graph.initializer.append(numpy_helper.from_array(np.asarray(arr, np.float32), name))
    return name


producer = {o: n for n in g.node for o in n.output}
new_nodes = []
replace = {}        # 旧输出名 -> 新输出名
handled = set()     # 需要删除的旧节点 id

# ---------- 1. Where(Equal(..., inf), u, sp) -> 稳定 softplus ----------
done = 0
for n in list(g.node):
    if n.op_type != "Where" or len(n.input) != 3:
        continue
    eq = producer.get(n.input[0])
    if eq is None or eq.op_type != "Equal":
        continue
    if not any(is_inf_const(i) for i in eq.input):
        continue

    u = n.input[1]
    tag = f"sp{done}"
    one = add_const(g, "one_sp", [1.0])
    new_nodes += [
        helper.make_node("Relu", [u], [f"{tag}_relu"], name=f"{tag}_relu_n"),
        helper.make_node("Abs", [u], [f"{tag}_abs"], name=f"{tag}_abs_n"),
        helper.make_node("Neg", [f"{tag}_abs"], [f"{tag}_neg"], name=f"{tag}_neg_n"),
        helper.make_node("Exp", [f"{tag}_neg"], [f"{tag}_exp"], name=f"{tag}_exp_n"),
        helper.make_node("Add", [f"{tag}_exp", one], [f"{tag}_p1"], name=f"{tag}_p1_n"),
        helper.make_node("Log", [f"{tag}_p1"], [f"{tag}_log"], name=f"{tag}_log_n"),
        helper.make_node("Add", [f"{tag}_relu", f"{tag}_log"], [f"{tag}_out"], name=f"{tag}_out_n"),
    ]
    replace[n.output[0]] = f"{tag}_out"
    handled.add(id(n))
    done += 1
print(f"改写溢出保护型 Where: {done} 个")

# ---------- 2. Max(0, x) -> Relu(x) ----------
max_fix = 0
for n in list(g.node):
    if n.op_type != "Max" or len(n.input) != 2:
        continue
    a, b = n.input
    if is_zero_const(a) or is_zero_const(b):
        src = b if is_zero_const(a) else a
        new_nodes.append(helper.make_node("Relu", [src], [n.output[0]], name=(n.name or "max") + "_relu"))
        handled.add(id(n))
        max_fix += 1
print(f"Max(0,x) -> Relu: {max_fix} 个")

# ---------- 3. 改引用（只改使用方，不动被删节点自身） ----------
if replace:
    for n in g.node:
        if id(n) in handled:
            continue
        for i, v in enumerate(n.input):
            if v in replace:
                n.input[i] = replace[v]
    for o in g.output:
        if o.name in replace:
            o.name = replace[o.name]

# ---------- 4. 删除旧节点，加入新节点，拓扑重排 + DCE ----------
kept = [n for n in g.node if id(n) not in handled]
del g.node[:]
g.node.extend(kept)
g.node.extend(new_nodes)


def topo_sort(graph):
    from collections import deque
    init = {i.name for i in graph.initializer} | {i.name for i in graph.input}
    producer = {o: idx for idx, n in enumerate(graph.node) for o in n.output}
    n_nodes = len(graph.node)
    indeg = [0] * n_nodes
    children = [[] for _ in range(n_nodes)]
    for idx, n in enumerate(graph.node):
        deps = {producer[i] for i in n.input
                if i and i not in init and i in producer} - {idx}
        indeg[idx] = len(deps)
        for p in deps:
            children[p].append(idx)
    q = deque(i for i in range(n_nodes) if indeg[i] == 0)
    order = []
    while q:
        i = q.popleft()
        order.append(i)
        for c in children[i]:
            indeg[c] -= 1
            if indeg[c] == 0:
                q.append(c)
    if len(order) != n_nodes:
        raise RuntimeError(f"图中存在环：{n_nodes - len(order)} 个节点无法排序")
    return [graph.node[i] for i in order]


sorted_nodes = topo_sort(g)
del g.node[:]
g.node.extend(sorted_nodes)

# DCE：不动点法求可达集合（不依赖节点顺序）
need = {o.name for o in g.output}
changed = True
while changed:
    changed = False
    for n in g.node:
        if any(o in need for o in n.output):
            for i in n.input:
                if i and i not in need:
                    need.add(i)
                    changed = True
n_before = len(g.node)
alive = [n for n in g.node if any(o in need for o in n.output)]
del g.node[:]
g.node.extend(alive)
print(f"死代码消除: {n_before} -> {len(g.node)} 个节点")

used = {i for n in g.node for i in n.input if i} | {o.name for o in g.output}
keep_init = [i for i in g.initializer if i.name in used]
n_init = len(g.initializer)
del g.initializer[:]
g.initializer.extend(keep_init)
print(f"清理 initializer: {n_init} -> {len(keep_init)}")

# 清理已失效的 value_info（避免误导 rknn）
vi_names = {i for n in g.node for i in list(n.input) + list(n.output)} | used
keep_vi = [v for v in g.value_info if v.name in vi_names]
del g.value_info[:]
g.value_info.extend(keep_vi)

onnx.save(m, DST)


# ---------- 5. 数值验证 ----------
def run(path, feed):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    feed = dict(feed)
    for inp in s.get_inputs():
        if inp.name not in feed:  # 例如带 mask 导出的 pad_mask
            feed[inp.name] = np.ones(
                [d if isinstance(d, int) else 1 for d in inp.shape], dtype=np.float32)
    return s.run(None, feed)[0]


print("\n数值验证（多尺度输入）:")
worst = 0.0
for scale in (0.5, 1.0, 2.0, 3.0):
    rng = np.random.default_rng(7)
    feed = {
        "t": np.array([0.5], dtype=np.float32),
        "x": (rng.standard_normal((1, TA, 100)) * scale).astype(np.float32),
        "text_condition": (rng.standard_normal((1, TA, 100)) * scale).astype(np.float32),
        "speech_condition": (rng.standard_normal((1, TA, 100)) * scale).astype(np.float32),
        "guidance_scale": np.array([1.5], dtype=np.float32),
    }
    y0, y1 = run(SRC, feed), run(DST, feed)
    d = np.abs(y0 - y1)
    rel = float(d.max() / (np.abs(y0).max() + 1e-12))
    worst = max(worst, rel)
    print(f"  scale={scale}: 最大绝对误差 {d.max():.3e} | 相对 {rel:.3e} | "
          f"参考RMS {float(np.sqrt((y0**2).mean())):.4f}")

print(f"\n最差相对误差 {worst:.3e} ->", "通过" if worst < 1e-4 else "需检查")
print(f"文件 {os.path.getsize(DST)/1048576:.1f} MB")
