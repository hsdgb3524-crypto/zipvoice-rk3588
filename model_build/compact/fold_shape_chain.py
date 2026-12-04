"""把静态 shape 下的 shape 派生链常量化。

思路：模型里 Shape 节点的输出只依赖张量形状（本图输入固定 1x200x100，
形状恒定），因此可以：
  1. 把 Constant 节点折叠成 initializer；
  2. 从 Shape 节点出发，沿纯 shape 算术算子（Gather/Unsqueeze/Concat/
     Slice/Cast/算术/比较等）做数据流传播，得到整条 shape 链；
  3. 把这些张量临时挂成图输出，用 ONNX Runtime 跑一次**真实输入**，
     读出每个 shape 张量的真实数值（不依赖 shape inference，避免图中
     矛盾的 shape 声明带来错误）；
  4. 用读到的常量替换它们，删掉产生它们的节点。

用法: python fold_shape_chain.py <in.onnx> <out.onnx> [TA] [--drop-vi]
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

SRC = sys.argv[1]
DST = sys.argv[2]
args = [a for a in sys.argv[3:] if not a.startswith("--")]
TA = int(args[0]) if args else 200
DROP_VI = "--drop-vi" in sys.argv

m = onnx.load(SRC)
g = m.graph


def op_count(graph):
    c = {}
    for n in graph.node:
        c[n.op_type] = c.get(n.op_type, 0) + 1
    return c


before = op_count(g)
print(f"折叠前: 节点 {sum(before.values())}, initializer {len(g.initializer)}", flush=True)

# ---------- 1. Constant -> initializer ----------
n_const = 0
for n in list(g.node):
    if n.op_type != "Constant":
        continue
    t = None
    for a in n.attribute:
        if a.name == "value":
            t = a.t
        elif a.name == "value_int":
            t = helper.make_tensor("v", TensorProto.INT64, [], [a.i])
        elif a.name == "value_float":
            t = helper.make_tensor("v", TensorProto.FLOAT, [], [a.f])
        elif a.name == "value_ints":
            t = helper.make_tensor("v", TensorProto.INT64, [len(a.ints)], list(a.ints))
        elif a.name == "value_floats":
            t = helper.make_tensor("v", TensorProto.FLOAT, [len(a.floats)], list(a.floats))
    if t is None:
        continue
    g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(t), n.output[0]))
    g.node.remove(n)
    n_const += 1
print(f"Constant -> initializer: {n_const}", flush=True)

# ---------- 2. 求 shape 链 ----------
PROP_OPS = {
    "Gather", "GatherElements", "Squeeze", "Unsqueeze", "Concat", "Slice", "Cast",
    "Mul", "Add", "Sub", "Div", "ReduceProd", "Range", "Min", "Max", "Floor", "Ceil",
    "Equal", "Less", "Greater", "LessOrEqual", "GreaterOrEqual", "Where", "Not",
    "And", "Or", "Identity", "Mod", "Abs", "Neg", "Pow", "Sqrt", "ReduceMax",
    # Reshape/Transpose 作用在纯常量上时可以折叠（输入含数据张量的不受影响，
    # 因为传播要求全部输入都已是常量）
    "Reshape", "Transpose",
    # ConstantOfShape 只依赖形状输入，静态 shape 下输出恒定，可一并折叠
    "ConstantOfShape",
}

init_names = {i.name for i in g.initializer}
# 已知常量集合：从所有 initializer 出发，外加 Shape 节点输出
# （ConstantOfShape 等算子的输入往往已是常量，需要从 init 起点才能传播到）
shape_t = set(init_names)
for n in g.node:
    if n.op_type == "Shape":
        shape_t.update(n.output)

rounds = 0
while True:
    added = False
    rounds += 1
    for n in g.node:
        if n.op_type not in PROP_OPS:
            continue
        touched, ok = False, True
        for i in n.input:
            if i == "":
                continue
            if i in shape_t:
                touched = True
            elif i in init_names:
                pass
            else:
                ok = False
                break
        if ok and touched:
            for o in n.output:
                if o not in shape_t:
                    shape_t.add(o)
                    added = True
    if not added or rounds > 50:
        break

shape_t = {t for t in shape_t if t not in init_names}
print(f"shape 链张量: {len(shape_t)} 个 (传播 {rounds} 轮)", flush=True)

# ---------- 3. 挂成输出并用 ORT 求值 ----------
vi = {}
try:
    m_inf = onnx.shape_inference.infer_shapes(m, strict_mode=False)
    vi = {v.name: v for v in list(m_inf.graph.value_info)}
except Exception as e:
    print("shape_inference 失败（忽略）:", e)

have = {o.name for o in g.output}
names = []
for t in sorted(shape_t):
    if t in have:
        continue
    g.output.append(vi[t] if t in vi and vi[t].type.tensor_type.elem_type else
                    helper.make_empty_tensor_value_info(t))
    names.append(t)

TMP = "/tmp/_fold_probe.onnx"
onnx.save(m, TMP)

rng = np.random.default_rng(42)
feed = {
    "t": np.array([0.5], dtype=np.float32),
    "x": rng.standard_normal((1, TA, 100), dtype=np.float32),
    "text_condition": rng.standard_normal((1, TA, 100), dtype=np.float32),
    "speech_condition": rng.standard_normal((1, TA, 100), dtype=np.float32),
    "guidance_scale": np.array([1.5], dtype=np.float32),
}

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
so.log_severity_level = 3
sess = ort.InferenceSession(TMP, so, providers=["CPUExecutionProvider"])
for inp in sess.get_inputs():
    if inp.name not in feed:  # 例如带 mask 导出的 pad_mask
        feed[inp.name] = np.ones((1, TA), dtype=np.float32)
outs = sess.run(names, feed)
vals = {k: v for k, v in zip(names, outs)}
print(f"ORT 求值成功: {len(vals)} 个常量", flush=True)

# ---------- 4. 替换常量 ----------
drop = []
for n in g.node:
    if n.op_type in ("Shape",) or (n.op_type in PROP_OPS and all(o in shape_t or o in vals for o in n.output)):
        if all((o in shape_t) or (o in vals) for o in n.output):
            drop.append(n)
for n in drop:
    g.node.remove(n)
print(f"删除节点: {len(drop)}", flush=True)

for t in names:
    if t in shape_t:
        g.initializer.append(numpy_helper.from_array(vals[t], t))

# 移除临时输出
keep = [o for o in g.output if o.name not in shape_t]
del g.output[:]
g.output.extend(keep)

# 清理矛盾的 value_info（本图 shape 声明与实际不符，会误导 rknn）
n_vi = len(g.value_info)
if DROP_VI:
    del g.value_info[:]
    print(f"清理 value_info: {n_vi} 条", flush=True)

onnx.save(m, DST)

after = op_count(g)
print(f"\n折叠后: 节点 {sum(after.values())}, initializer {len(g.initializer)}", flush=True)
print("变化:", {k: (before.get(k, 0), after.get(k, 0)) for k in set(before) | set(after)
                if before.get(k, 0) != after.get(k, 0)})

# ---------- 5. 数值验证 ----------
def run(path, mode):
    o = ort.SessionOptions()
    o.graph_optimization_level = mode
    o.log_severity_level = 3
    s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    return s.run(None, feed)[0]


y0 = run(SRC, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
y1 = run(DST, ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
d = np.abs(y0 - y1)
print(f"\n数值验证: 最大误差 {d.max():.3e} | 平均 {d.mean():.3e}")
print("结论:", "完全一致" if d.max() == 0 else ("可接受" if d.max() < 1e-5 else "有偏差!"))
import os
print(f"文件 {os.path.getsize(DST)/1048576:.1f} MB")
