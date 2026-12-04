"""Build one isolated FP16 master or no-weight slave; never overwrite."""
import argparse
import json
import resource
import time
from pathlib import Path
from rknn.api import RKNN


def main():
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('output')
    ap.add_argument('--slave',action='store_true');args=ap.parse_args()
    out=Path(args.output);assert not out.exists(),out
    info=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    assert int(info['MemAvailable'].split()[0])>6*1024*1024,'less than 6 GiB free'
    cfg=dict(target_platform='rk3588',optimization_level=3,single_core_mode=True,
             enable_flash_attention=False,remove_reshape=False,compress_weight=False,model_pruning=False)
    if args.slave:cfg['remove_weight']=True
    report=dict(source=args.source,output=args.output,config=cfg,do_quantization=False,stages={})
    start=time.monotonic();r=RKNN(verbose=False)
    try:
        for name,fn in [('config',lambda:r.config(**cfg)),('load',lambda:r.load_onnx(model=args.source)),
                        ('build',lambda:r.build(do_quantization=False)),('export',lambda:r.export_rknn(str(out)))]:
            t=time.monotonic();ret=fn();report['stages'][name]=dict(rc=ret,seconds=time.monotonic()-t)
            print(name,report['stages'][name],flush=True);assert ret in (0,None),(name,ret)
        report.update(passed=True,model_bytes=out.stat().st_size)
    except BaseException as e:
        report.update(passed=False,error=repr(e));raise
    finally:
        report.update(wall_s=time.monotonic()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        out.with_suffix('.build.json').write_text(json.dumps(report,indent=2));r.release()
        print('RESULT',json.dumps(report),flush=True)


if __name__=='__main__':main()
