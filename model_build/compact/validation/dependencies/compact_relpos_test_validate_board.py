"""Bounded board validation. Each model runs in a fresh process; flags=0."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
from pathlib import Path
import statistics
import sys
import threading
import time

import numpy as np

sys.path.insert(0, "/path/to/board-tts")
import rknn_pool as rp


class MemSize(ctypes.Structure):
    _fields_ = [("total_weight_size", ctypes.c_uint32),
                ("total_internal_size", ctypes.c_uint32),
                ("total_dma_allocated_size", ctypes.c_uint64),
                ("total_sram_size", ctypes.c_uint32),
                ("free_sram_size", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32*10)]


def query_memory(ctx):
    mem = MemSize()
    ret = ctx.lib.rknn_query(ctx.ctx, 6, ctypes.byref(mem), ctypes.sizeof(mem))
    if ret:
        raise RuntimeError("RKNN_QUERY_MEM_SIZE="+str(ret))
    return {key: int(getattr(mem, key)) for key, _ in MemSize._fields_ if key != "reserved"}


def process_memory():
    result = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines()[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            if key in ["Rss", "Pss", "Private_Clean", "Private_Dirty", "Shared_Clean", "Shared_Dirty"]:
                result[key+"_kib"] = int(value.strip().split()[0])
    return result


def metrics(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return dict(finite=bool(np.isfinite(b).all()),
                cosine=float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)),
                relative_rmse=float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-30)),
                max_abs=float(np.max(np.abs(a-b))))


def trace(path, frames):
    raw = np.fromfile(str(path), dtype="<f4")
    assert raw.size == 1+3*frames*100+frames
    arrays = [raw[:1].copy()] + [a.reshape(1, frames, 100).copy()
              for a in np.split(raw[1:1+3*frames*100], 3)]
    return arrays+[np.ones(1, np.float32), raw[-frames:].reshape(1, frames).copy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print("START", args.label, flush=True)
    cap, out = Path(args.capture), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cap/"capture_meta.json").read_text())
    b, t, p = [meta[k] for k in ("B", "T", "P")]
    arrays = [trace(cap/("step_%d.f32" % j), b) for j in range(4)]
    oracle = np.load(args.reference)
    teacher_ref, final_ref = oracle["teacher"], oracle["final"]
    result = dict(label=args.label, model=args.model, model_bytes=Path(args.model).stat().st_size,
                  meta=meta, flags=0, before=process_memory(), timings={},
                  timing_scope="decoder calls with identical recorded step0; inputs/run/outputs included; not full audio RTF")
    print("INPUT_READY", flush=True)
    # Match the SDK: duplicate every context before the first inference.
    # Duplicating an already-executed context aborts this Runtime build.
    pool = rp.BucketPool(args.model, b, n=3, verbose=False)
    try:
        ctx = pool[0]
        result["input_dims"], result["output_dims"] = ctx.in_dims, ctx.out_dims
        assert ctx.in_dims == [[1], [1,b,100], [1,b,100], [1,b,100], [1], [1,b]]
        assert ctx.out_dims == [[1,b,100]]
        result["primary_query_memory"] = query_memory(ctx)
        result["triple_loaded_process_memory"] = process_memory()
        print("INIT_AND_MEMORY_OK", flush=True)
        ctx.run(*arrays[0])  # Warmup only; excluded from timed repeats.
        print("WARMUP_OK", flush=True)
        teacher = [ctx.run(*a) for a in arrays]
        print("TEACHER_OK", flush=True)
        x = arrays[0][1].copy()
        times = np.asarray(meta["times"], dtype=np.float32)
        for j in range(4):
            feed = list(arrays[j]); feed[1] = x
            v = ctx.run(*feed)
            x[:, :t] += (times[j+1]-times[j])*v[:, :t]
        print("FOUR_STEP_OK", flush=True)
        result["teacher_vs_fp32_target"] = [metrics(a[:,p:t], v[:,p:t]) for a, v in zip(teacher_ref, teacher)]
        result["teacher_vs_fp32_valid"] = [metrics(a[:,:t], v[:,:t]) for a, v in zip(teacher_ref, teacher)]
        result["four_step_vs_fp32_target"] = metrics(final_ref[:,p:t], x[:,p:t])
        result["four_step_vs_fp32_valid"] = metrics(final_ref[:,:t], x[:,:t])
        np.savez(str(out/(args.label+"_outputs.npz")), teacher=np.asarray(teacher), final=x)
        single = []
        for _ in range(3):
            start = time.perf_counter()
            y = ctx.run(*arrays[0])
            assert np.isfinite(y).all()
            single.append(time.perf_counter()-start)
        result["timings"]["one_core"] = dict(samples_seconds=single, median_seconds=statistics.median(single))
        result["triple_resident_one_core_warm_process_memory"] = process_memory()
        print("SINGLE_TIMING_OK", single, flush=True)
        batch, per_core = [], []
        with ThreadPoolExecutor(max_workers=3) as executor:
            for attempt in range(4):
                gate = threading.Barrier(4)

                def task(i):
                    gate.wait()
                    start = time.perf_counter()
                    y = pool[i].run(*arrays[0])
                    return y, time.perf_counter()-start

                futures = [executor.submit(task, i) for i in range(3)]
                start = time.perf_counter(); gate.wait()
                done = [f.result() for f in futures]
                elapsed = time.perf_counter()-start
                for y, _ in done:
                    assert np.isfinite(y).all()
                    assert np.array_equal(y, teacher[0]), "Different NPU core result"
                if attempt:
                    batch.append(elapsed); per_core.append([d for _, d in done])
        result["timings"]["three_cores_parallel"] = dict(samples_seconds=batch, median_seconds=statistics.median(batch), per_core_seconds=per_core)
        result["triple_warm_process_memory"] = process_memory()
        checks = result["teacher_vs_fp32_target"]+[result["four_step_vs_fp32_target"]]
        result["numerical_pass"] = all(r["finite"] and r["cosine"] >= 0.999 and r["relative_rmse"] <= 0.05 for r in checks)
        result["cross_core_exact"] = True
        for name in ["governor", "cur_freq"]:
            path = Path("/sys/class/devfreq/fdab0000.npu")/name
            if path.exists():
                result["npu_"+name] = path.read_text().strip()
        (out/(args.label+"_board.json")).write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
    finally:
        pool.release()


if __name__ == "__main__":
    main()
