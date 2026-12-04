"""带 mask 输入的静态导出：让 padding 区被 attention 真正屏蔽。

与 export_static.py 的唯一区别是 decoder 多一个输入 `pad_mask`（float [1,T]，
1=有效，0=填充），内部转成 bool 后传给 padding_mask，attention 会把填充位
置的 key 置为 -1000，使填充不影响有效区的输出。

这样固定形状 + 任意长度 padding 就不再污染结果，不必再按 64 帧细分桶。

用法: python export_masked.py <frames> <out.onnx>
"""
import copy
import json
import sys
import time

import numpy as np
import torch

UPSTREAM = "/tmp/ZipVoice"
CKPT_DIR = "/tmp/zv_ckpt"
sys.path.insert(0, UPSTREAM)

from zipvoice.models.zipvoice_distill import ZipVoiceDistill  # noqa: E402
from zipvoice.models.modules.scaling import (  # noqa: E402
    SwooshL, SwooshLOnnx, SwooshR, SwooshROnnx,
)
from zipvoice.models.modules.zipformer import SimpleDownsample  # noqa: E402
from zipvoice.utils.scaling_converter import convert_scaled_to_non_scaled  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

FRAMES = int(sys.argv[1])
OUT = sys.argv[2]
torch.set_num_threads(8)

cfg = json.load(open(f"{CKPT_DIR}/model.json", encoding="utf-8"))
entries = {}
for line in open(f"{CKPT_DIR}/tokens.txt", encoding="utf-8").read().splitlines():
    tok, idx = line.rsplit("\t", 1)
    entries[tok] = int(idx)
print(f"词表 {len(entries)} 个 token, pad_id={entries['_']}")

model = ZipVoiceDistill(**cfg["model"], vocab_size=len(entries), pad_id=entries["_"])
weights = load_file(f"{CKPT_DIR}/model.safetensors")
model.load_state_dict(weights, strict=True)
model.eval()
print("权重加载完成")


class MaskedFlow(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, t, x, text_condition, speech_condition, guidance_scale, pad_mask):
        combined = torch.cat((x, text_condition, speech_condition), dim=2)
        # pad_mask: 1=有效 0=填充；转成浮点 mask（1=被屏蔽）走加法路径，
        # 避免 masked_fill 导出成 Where 后在 RK3588 上回退 CPU。
        padding_mask = 1.0 - pad_mask
        return self.decoder(
            x=combined, t=t, padding_mask=padding_mask, guidance_scale=guidance_scale
        )


class StaticDownsample(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.bias = original.bias
        self.factor = original.downsample

    def forward(self, source):
        length, batch, channels = source.shape
        pad = (-int(length)) % self.factor
        if pad:
            source = torch.cat((source, source[-1:].repeat(pad, 1, 1)), dim=0)
        grouped = source.reshape((int(length) + pad) // self.factor,
                                 self.factor, batch, channels)
        w = self.bias.softmax(0).reshape(1, self.factor, 1, 1)
        return (grouped * w).sum(dim=1)


def prepare(module):
    convert_scaled_to_non_scaled(module, inplace=True, is_onnx=False)
    swaps = []
    for name, child in module.named_modules():
        if isinstance(child, SwooshL):
            swaps.append((name, SwooshLOnnx()))
        elif isinstance(child, SwooshR):
            swaps.append((name, SwooshROnnx()))
        elif isinstance(child, SimpleDownsample):
            swaps.append((name, StaticDownsample(child)))
    for name, new in swaps:
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attr, new)
    print(f"模块替换: SwooshL/R + SimpleDownsample 共 {len(swaps)} 处")


flow = MaskedFlow(model.fm_decoder).eval()
prepare(flow)

torch.manual_seed(0)
feat = cfg["model"]["feat_dim"]
values = (
    torch.tensor([0.25]),
    torch.randn(1, FRAMES, feat),
    torch.randn(1, FRAMES, feat),
    torch.randn(1, FRAMES, feat),
    torch.tensor([1.5]),
    torch.ones(1, FRAMES),
)

with torch.inference_mode():
    flow(*values)  # 触发相对位置缓存
    traced = torch.jit.trace(flow, values)
    t0 = time.time()
    torch.onnx.export(
        traced, values, OUT, opset_version=13,
        input_names=["t", "x", "text_condition", "speech_condition",
                     "guidance_scale", "pad_mask"],
        output_names=["velocity"], dynamo=False, do_constant_folding=True,
    )
print(f"导出耗时 {time.time()-t0:.1f}s")

import onnx  # noqa: E402
import collections  # noqa: E402

m = onnx.load(OUT, load_external_data=False)
c = collections.Counter(n.op_type for n in m.graph.node)
nbytes = sum(int(np.prod(i.dims)) * 4 for i in m.graph.initializer if len(i.dims))
print(f"\n节点数 {sum(c.values())}  初始化器 {len(m.graph.initializer)} 个 {nbytes/1048576:.1f}MB")
for k, v in c.most_common(16):
    print(f"  {k:16s} {v}")
