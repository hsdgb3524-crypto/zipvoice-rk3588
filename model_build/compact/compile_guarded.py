"""Same FP16 RKNN configuration, with a per-build cgroup memory budget."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if os.environ.get('ZV_BOUNDED_COMPILER') != '1':
        args = ['systemd-run', '--user', '--scope', '--quiet', '-p', 'MemoryHigh=5G',
                '-p', 'MemoryMax=6G', '-p', 'MemorySwapMax=2G', sys.executable,
                str(Path(__file__).resolve()), *sys.argv[1:]]
        return subprocess.call(args, env=dict(os.environ, ZV_BOUNDED_COMPILER='1'))
    from rknn.api import RKNN
    ap = argparse.ArgumentParser()
    ap.add_argument('source'); ap.add_argument('output')
    ap.add_argument('--slave', action='store_true')
    args = ap.parse_args()
    source, out = Path(args.source), Path(args.output)
    if out.exists():
        raise ValueError('refusing to overwrite ' + str(out))
    available = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
                     if x.startswith('MemAvailable:'))
    if available <= int(5.5 * 1024 * 1024):
        raise RuntimeError('less than 5.5 GiB free (bounded compiler)')
    cfg = dict(target_platform='rk3588', optimization_level=3, single_core_mode=True,
               enable_flash_attention=False, remove_reshape=False,
               compress_weight=False, model_pruning=False)
    if args.slave:
        cfg['remove_weight'] = True
    source_hash = digest(source)
    report = dict(source=str(source), source_sha256=source_hash, output=str(out), config=cfg,
                  do_quantization=False, stages={}, memory_policy=dict(
                      high_gib=5, max_gib=6, swap_max_gib=2, min_available_gib=5.5,
                      cgroup=Path('/proc/self/cgroup').read_text().strip()))
    start = time.monotonic()
    r = RKNN(verbose=False)
    try:
        for name, fn in [('config', lambda: r.config(**cfg)),
                         ('load', lambda: r.load_onnx(model=str(source))),
                         ('build', lambda: r.build(do_quantization=False)),
                         ('export', lambda: r.export_rknn(str(out)))]:
            t = time.monotonic(); ret = fn()
            report['stages'][name] = dict(rc=ret, seconds=time.monotonic() - t)
            print(name, report['stages'][name], flush=True)
            if ret not in (0, None):
                raise RuntimeError('%s returned %r' % (name, ret))
        if digest(source) != source_hash:
            raise RuntimeError('ONNX source changed during compilation')
        report.update(passed=True, model_bytes=out.stat().st_size, model_sha256=digest(out))
    except BaseException as e:
        report.update(passed=False, error=repr(e))
        raise
    finally:
        report.update(wall_s=time.monotonic()-start,
                      max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        out.with_suffix('.build.json').write_text(json.dumps(report, indent=2))
        r.release()
        print('RESULT', json.dumps(report), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
