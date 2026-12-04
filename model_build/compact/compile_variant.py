"""One isolated FP16 build with production-equivalent compiler settings."""
import argparse
import json
import os
import resource
import time
from pathlib import Path

from rknn.api import RKNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("output")
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--opt", type=int, default=3)
    ap.add_argument("--compress", action="store_true")
    args = ap.parse_args()
    out = Path(args.output).resolve()
    if out.exists():
        raise FileExistsError(out)
    # Guard against user workloads starting after the earlier inspection.
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available_kib = int(info["MemAvailable"].strip().split()[0])
    if available_kib < 6*1024*1024:
        raise RuntimeError("Less than 6 GiB MemAvailable: compilation not started")
    cfg = dict(target_platform="rk3588", optimization_level=args.opt,
               enable_flash_attention=False, remove_reshape=False,
               compress_weight=args.compress, model_pruning=False)
    if args.single:cfg['single_core_mode']=True
    report = dict(model=str(Path(args.model).resolve()), output=str(out), config=cfg,
                  available_kib_at_start=available_kib, pid=os.getpid(), stages={})
    start = time.monotonic()
    rknn = RKNN(verbose=False)
    try:
        for label, fn in [
            ("config", lambda: rknn.config(**cfg)),
            ("load_onnx", lambda: rknn.load_onnx(model=args.model)),
            ("build", lambda: rknn.build(do_quantization=False)),
            ("export", lambda: rknn.export_rknn(str(out))),
        ]:
            stamp = time.monotonic()
            ret = fn()
            report["stages"][label] = dict(return_code=ret, seconds=time.monotonic()-stamp)
            print(label, report["stages"][label], flush=True)
            if ret not in (0, None):
                raise RuntimeError(label+" failed: "+str(ret))
        report["model_bytes"] = out.stat().st_size
        report["passed"] = True
    except BaseException as exc:
        report.update(passed=False, error=repr(exc))
        raise
    finally:
        report["wall_seconds"] = time.monotonic()-start
        report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.with_suffix(".build.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        rknn.release()


if __name__ == "__main__":
    main()
