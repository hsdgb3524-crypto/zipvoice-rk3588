# -*- coding: utf-8 -*-
"""
Setup reused buckets: 512, 896, 1024.
Verifies SHA256 checksums and prepares oracle_cases.npz.
"""
import os
import sys
import json
import shutil
import hashlib
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/path/to/zipvoice-workspace')
BASE_DIR = ROOT / 'research_20261107/bucket_inventory_2to5s'

sys.path.insert(0, '/tmp/ZipVoice')
from zipvoice.models.zipvoice_distill import ZipVoiceDistill
from zipvoice.models.modules.scaling import SwooshL, SwooshLOnnx, SwooshR, SwooshROnnx
from zipvoice.models.modules.zipformer import SimpleDownsample
from zipvoice.utils.scaling_converter import convert_scaled_to_non_scaled
from safetensors.torch import load_file

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

class MaskedFlow(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
    def forward(self, t, x, text_condition, speech_condition, guidance_scale, pad_mask):
        combined = torch.cat((x, text_condition, speech_condition), dim=2)
        padding_mask = 1.0 - pad_mask
        return self.decoder(x=combined, t=t, padding_mask=padding_mask, guidance_scale=guidance_scale)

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
        grouped = source.reshape((int(length) + pad) // self.factor, self.factor, batch, channels)
        w = self.bias.softmax(0).reshape(1, self.factor, 1, 1)
        return (grouped * w).sum(dim=1)

def prepare_flow():
    cfg = json.load(open("/tmp/zv_ckpt/model.json", encoding="utf-8"))
    entries = {}
    for line in open("/tmp/zv_ckpt/tokens.txt", encoding="utf-8").read().splitlines():
        tok, idx = line.rsplit("	", 1)
        entries[tok] = int(idx)
    model = ZipVoiceDistill(**cfg["model"], vocab_size=len(entries), pad_id=entries["_"])
    weights = load_file("/tmp/zv_ckpt/model.safetensors")
    model.load_state_dict(weights, strict=True)
    model.eval()
    
    convert_scaled_to_non_scaled(model, inplace=True, is_onnx=False)
    swaps = []
    for name, child in model.named_modules():
        if isinstance(child, SwooshL): swaps.append((name, SwooshLOnnx()))
        elif isinstance(child, SwooshR): swaps.append((name, SwooshROnnx()))
        elif isinstance(child, SimpleDownsample): swaps.append((name, StaticDownsample(child)))
    for name, new in swaps:
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, new)
    flow = MaskedFlow(model.fm_decoder).eval()
    return flow

def generate_pytorch_oracle_cases(flow, size, build_dir):
    rng = np.random.default_rng(42 + size)
    t1 = max(128, int(round(size * 0.45)))
    t2 = int(round(size * 0.75))
    t3 = min(size, max(size - 32, int(round(size * 0.95))))
    test_lengths = sorted(list(set([t1, t2, t3])))
    
    arrays = {}
    review = []
    for i, T_val in enumerate(test_lengths):
        x = rng.standard_normal((1, size, 100)).astype(np.float32)
        tc = (rng.standard_normal(x.shape) * 0.1).astype(np.float32)
        sc = np.zeros_like(x)
        p_len = min(235, max(1, T_val - 50))
        sc[:, :p_len] = rng.standard_normal((1, p_len, 100)) * 0.1
        mask = np.zeros((1, size), np.float32)
        mask[:, :T_val] = 1.0
        for a in [x, tc, sc]:
            a[:, T_val:] = a[:, T_val - 1 : T_val]
        
        t = np.array([0.3], np.float32)
        g = np.ones(1, np.float32)
        
        with torch.inference_mode():
            expected = flow(
                torch.from_numpy(t),
                torch.from_numpy(x),
                torch.from_numpy(tc),
                torch.from_numpy(sc),
                torch.from_numpy(g),
                torch.from_numpy(mask)
            ).numpy()
        
        arrays[f'c{i}_t'] = t
        arrays[f'c{i}_x'] = x
        arrays[f'c{i}_text_condition'] = tc
        arrays[f'c{i}_speech_condition'] = sc
        arrays[f'c{i}_guidance_scale'] = g
        arrays[f'c{i}_pad_mask'] = mask
        arrays[f'c{i}_T_val'] = np.array([T_val], np.int32)
        arrays[f'c{i}_expected'] = expected
        review.append(dict(case=i, T_val=T_val, shape=list(expected.shape)))
    
    arrays['num_cases'] = np.array([len(test_lengths)], np.int32)
    arrays['bucket_size'] = np.array([size], np.int32)
    np.savez_compressed(build_dir / 'oracle_cases.npz', **arrays)
    print(f"Generated oracle_cases.npz for bucket {size}: {review}", flush=True)

def setup_896():
    size = 896
    build_dir = BASE_DIR / f'build_{size}'
    build_dir.mkdir(parents=True, exist_ok=True)
    
    src_model = ROOT / 'research_20261106/bucket_corpus_20261106/build_896/decoder_corpus_896.rknn'
    expected_sha = 'bbafe9424015a7e979435db290e1b86e538906004cf938d214e53e1bfbdc3869'
    actual_sha = sha256_file(src_model)
    assert actual_sha == expected_sha, f"896 SHA mismatch: {actual_sha} vs {expected_sha}"
    
    dst_model = build_dir / 'decoder_896.rknn'
    if not dst_model.is_file():
        os.symlink(src_model, dst_model)
    # Also link original name
    dst_orig = build_dir / 'decoder_corpus_896.rknn'
    if not dst_orig.is_file():
        os.symlink(src_model, dst_orig)
    
    src_oracle = ROOT / 'research_20261106/bucket_corpus_20261106/build_896/oracle_cases.npz'
    dst_oracle = build_dir / 'oracle_cases.npz'
    if not dst_oracle.is_file():
        shutil.copy2(src_oracle, dst_oracle)
    
    src_val = ROOT / 'research_20261106/bucket_corpus_20261106/build_896/onnx_rewrite_validation.json'
    dst_val = build_dir / 'onnx_rewrite_validation.json'
    if not dst_val.is_file() and src_val.is_file():
        shutil.copy2(src_val, dst_val)
    
    status = dict(
        bucket=896,
        status='compiled_not_validated',
        reused_from=str(src_model),
        model=str(dst_model),
        model_bytes=src_model.stat().st_size,
        sha256=actual_sha,
        note='Reused from research_20261106/bucket_corpus_20261106/build_896'
    )
    (build_dir / 'status.json').write_text(json.dumps(status, indent=2))
    print("Bucket 896 setup complete!")

def setup_512_and_1024():
    flow = prepare_flow()
    
    # Bucket 512
    build_512 = BASE_DIR / 'build_512'
    build_512.mkdir(parents=True, exist_ok=True)
    src_512 = ROOT / 'jetson/rknn_out/decoder_m512.rknn'
    exp_sha_512 = 'f737ab16839924d7f4c6bcbd4ad55b183d148bab3e27aae4bb0f9623b37c9815'
    act_sha_512 = sha256_file(src_512)
    assert act_sha_512 == exp_sha_512, f"512 SHA mismatch: {act_sha_512} vs {exp_sha_512}"
    dst_512 = build_512 / 'decoder_512.rknn'
    if not dst_512.is_file():
        os.symlink(src_512, dst_512)
    dst_512_orig = build_512 / 'decoder_m512.rknn'
    if not dst_512_orig.is_file():
        os.symlink(src_512, dst_512_orig)
    generate_pytorch_oracle_cases(flow, 512, build_512)
    (build_512 / 'status.json').write_text(json.dumps(dict(
        bucket=512,
        status='compiled_not_validated',
        reused_from=str(src_512),
        model=str(dst_512),
        model_bytes=src_512.stat().st_size,
        sha256=act_sha_512,
        note='Reused from jetson/rknn_out/decoder_m512.rknn'
    ), indent=2))
    print("Bucket 512 setup complete!")
    
    # Bucket 1024
    build_1024 = BASE_DIR / 'build_1024'
    build_1024.mkdir(parents=True, exist_ok=True)
    src_1024 = ROOT / 'jetson/rknn_out/decoder_1024.rknn'
    exp_sha_1024 = '54163362afe2d705f2ee70428a76ada6a1d6709e8d5d9598aabb76412125353c'
    act_sha_1024 = sha256_file(src_1024)
    assert act_sha_1024 == exp_sha_1024, f"1024 SHA mismatch: {act_sha_1024} vs {exp_sha_1024}"
    dst_1024 = build_1024 / 'decoder_1024.rknn'
    if not dst_1024.is_file():
        os.symlink(src_1024, dst_1024)
    dst_1024_orig = build_1024 / 'decoder_new1024.rknn'
    if not dst_1024_orig.is_file():
        os.symlink(src_1024, dst_1024_orig)
    generate_pytorch_oracle_cases(flow, 1024, build_1024)
    (build_1024 / 'status.json').write_text(json.dumps(dict(
        bucket=1024,
        status='compiled_not_validated',
        reused_from=str(src_1024),
        model=str(dst_1024),
        model_bytes=src_1024.stat().st_size,
        sha256=act_sha_1024,
        note='Reused from jetson/rknn_out/decoder_1024.rknn'
    ), indent=2))
    print("Bucket 1024 setup complete!")

if __name__ == '__main__':
    setup_896()
    setup_512_and_1024()
    print("All 3 reused buckets setup successfully!")
