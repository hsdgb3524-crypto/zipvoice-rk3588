"""Isolated board gates: original oracle, FP16 four steps, three cores, shared binding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
import threading
import time
import numpy as np

sys.path.insert(0,'/path/to/board-tts')
import rknn_pool as rp
sys.path.insert(0,'/path/to/board-tts/research_20261109/compact_relpos_share_v3')
from validate_shared_board import SharedContext,trace

KEYS=['t','x','text_condition','speech_condition','guidance_scale','pad_mask']
TIMES=np.asarray([0,1/7,1/3,.6,1],dtype=np.float32)


def metric(a,b):
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel()
    return dict(finite=bool(np.isfinite(b).all()),cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)),
        relative_rmse=float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-30)),max_abs=float(np.max(np.abs(a-b))))


def memory():
    vals={}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        if ':' in line and line.split(':')[0] in ['Rss','Pss']:vals[line.split(':')[0]+'_kib']=int(line.split()[1])
    return vals


def cases(root,b):
    with np.load(str(root/'oracles'/('%d.npz'%b))) as z:
        rows=[]
        for i in range(3):
            base=[z['c%d_'%i+k].copy() for k in KEYS];mask=base[5].reshape(-1)
            assert np.isfinite(mask).all() and np.isin(mask,[0,1]).all()
            tval=int(np.count_nonzero(mask));assert 0<tval<=b
            assert (mask[:tval]==1).all() and (mask[tval:]==0).all()
            if 'c%d_T_val'%i in z:assert int(z['c%d_T_val'%i].reshape(-1)[0])==tval
            rows.append((base,tval,z['c%d_expected'%i].copy()))
    if b>=512:
        cap=Path('/path/to/board-tts/research_20261109/compact_relpos_opt_v2/diag7/capture')
        meta=json.loads((cap/'capture_meta.json').read_text());source=trace(cap/'step_1.f32',512);values=[]
        for i,a in enumerate(source):
            if i in [1,2,3]:
                v=np.repeat(a[:,-1:],b,axis=1);v[:,:512]=a;values.append(v)
            elif i==5:
                v=np.zeros((1,b),np.float32);v[:,:512]=a;values.append(v)
            else:values.append(a.copy())
        rows.append((values,meta['T'],None))
    return rows


def trajectory(ctx,base,tval):
    values=[]
    for t in TIMES[:4]:
        feed=list(base);feed[0]=np.asarray([t],dtype=np.float32);values.append(ctx.run(*feed))
    x=base[1].copy()
    for j in range(4):
        feed=list(base);feed[0]=TIMES[j:j+1];feed[1]=x
        v=ctx.run(*feed);x[:,:tval]+=(TIMES[j+1]-TIMES[j])*v[:,:tval]
    return np.asarray(values),x


def standalone(root,b,model=None,variant=None,canonical_output=False):
    d=root/'variants'/variant if variant else root/'buckets'/str(b)
    d.mkdir(parents=True,exist_ok=True)
    model=Path(model) if model else d/('standalone_%d.rknn'%b)
    report=dict(schema_version=2,frames=b,model=str(model),execution_mode="independent_core_parallel",before=memory(),oracle=[],cross_core=[],passed=False)
    pool=None;rows=cases(root,b);data={}
    try:
        pool=rp.BucketPool(str(model),b,n=3,cores=rp.CORE_MASKS)
        for i,(base,tval,ref) in enumerate(rows):
            y=pool[0].run(*base)
            if ref is not None:
                m=metric(ref[:,:tval],y[:,:tval])
                assert m['finite'] and m['cosine']>=.999 and m['relative_rmse']<.05,m
                report['oracle'].append(dict(T=tval,metric=m))
            def job(c):
                y=pool[c].run(*base)
                ts,x=trajectory(pool[c],base,tval)
                return y,ts,x
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures=[executor.submit(job,c) for c in range(3)]
                results=[future.result() for future in futures]
            for c,(y,ts,x) in enumerate(results):
                data['core%d_case%d_single'%(c,i)]=y
                data['core%d_case%d_time_sweep'%(c,i)]=ts;data['core%d_case%d_final'%(c,i)]=x
                first=data['core0_case%d_single'%i]
                exact=np.array_equal(y[:,:tval],first[:,:tval])
                report['cross_core'].append(dict(core=c,case=i,valid_exact=bool(exact),full_exact=bool(np.array_equal(y,first)),
                    valid=metric(first[:,:tval],y[:,:tval]),full=metric(first,y)))
                if not exact:
                    np.savez_compressed(str(d/('cross_core_failure.npz' if canonical_output else 'cross_core_failure.parallel.npz')),reference=first,actual=y,T=np.asarray([tval]))
                assert exact,'standalone valid-region cross-core difference: '+str(report['cross_core'][-1])
        report['after_runs']=memory();report['case_count']=len(rows);report['passed']=True
        np.savez_compressed(str(d/('fp16_reference.npz' if canonical_output else 'fp16_reference.parallel.npz')),**data)
    finally:
        if pool:pool.release()
        report['after_destroy']=memory();(d/('board_validation.json' if canonical_output else 'board_validation.parallel.json')).write_text(json.dumps(report,indent=2))
    print('STANDALONE_GATE',b,report['passed'],flush=True)


def pair(root,ab,canonical_output=False):
    d=root/('pair_%d_%d'%tuple(ab));report=dict(schema_version=2,pair=ab,execution_mode="independent_core_parallel",before=memory(),comparisons=[],concurrent=[],passed=False)
    donor=None;pools={};loaded={};reference={}
    overrides=json.loads((d/'consumers.json').read_text()) if (d/'consumers.json').exists() else {}
    try:
        donor=SharedContext(d/'compact_bank_donor.rknn',0,flags=0x200)
        for b in ab:
            consumer=Path(overrides[str(b)]) if str(b) in overrides else root/'buckets'/str(b)/('consumer_%d.rknn'%b)
            pools[b]=[SharedContext(consumer,c,source=donor) for c in range(3)]
            loaded[b]=cases(root,b)
            with np.load(str(root/'buckets'/str(b)/'fp16_reference.npz')) as z:reference[b]={k:z[k].copy() for k in z.files}
            for i,(base,tval,_) in enumerate(loaded[b]):
                def job(c):
                    y=pools[b][c].run(*base)
                    ts,x=trajectory(pools[b][c],base,tval)
                    return y,ts,x
                with ThreadPoolExecutor(max_workers=3) as executor:
                    futures=[executor.submit(job,c) for c in range(3)]
                    results=[future.result() for future in futures]
                for c,(y,ts,x) in enumerate(results):
                    expected=reference[b]
                    single=expected['core%d_case%d_single'%(c,i)];teacher=expected['core%d_case%d_time_sweep'%(c,i)];final=expected['core%d_case%d_final'%(c,i)]
                    exact=all(np.array_equal(a,z) for a,z in [(y[:,:tval],single[:,:tval]),(ts[:,:,:tval],teacher[:,:,:tval]),(x[:,:tval],final[:,:tval])])
                    report['comparisons'].append(dict(frames=b,core=c,case=i,exact=bool(exact),
                        single=metric(single[:,:tval],y[:,:tval]),final=metric(final[:,:tval],x[:,:tval])))
                    assert exact,'shared vs standalone differs: '+str(report['comparisons'][-1])
        mixed=[(b,i) for b in ab for i in range(len(loaded[b]))]
        with ThreadPoolExecutor(max_workers=3) as executor:
            for rotation in range(len(mixed)):
                barrier=threading.Barrier(4)
                def job(c):
                    b,i=mixed[(rotation+c)%len(mixed)];barrier.wait()
                    return b,i,c,pools[b][c].run(*loaded[b][i][0])
                jobs=[executor.submit(job,c) for c in range(3)];barrier.wait()
                for future in jobs:
                    b,i,c,y=future.result();tval=loaded[b][i][1]
                    exact=np.array_equal(y[:,:tval],reference[b]['core%d_case%d_single'%(c,i)][:,:tval])
                    report['concurrent'].append(dict(frames=b,case=i,core=c,exact=bool(exact)))
                    assert exact,'mixed shared concurrency changed output'
        report['after_runs']=memory();report['passed']=True
    finally:
        for b in sorted(pools,reverse=True):
            for ctx in reversed(pools[b]):ctx.release()
        if donor:donor.release()
        report['after_destroy']=memory();(d/('board_validation.json' if canonical_output else 'board_validation.parallel.json')).write_text(json.dumps(report,indent=2))
    print('PAIR_GATE',ab,report['passed'],flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--bucket',type=int);ap.add_argument('--pair',nargs=2,type=int)
    ap.add_argument('--model');ap.add_argument('--variant');ap.add_argument('--canonical-output',action='store_true');args=ap.parse_args()
    if args.variant and (not args.variant.replace('_','').isalnum()):ap.error('invalid variant name')
    root=Path(__file__).resolve().parent;lock=(root/'.npu_test.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    available=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    if available<5*1024*1024:raise RuntimeError('less than 5 GiB MemAvailable; postpone NPU gate')
    if args.bucket is not None:standalone(root,args.bucket,args.model,args.variant,args.canonical_output)
    elif args.pair:pair(root,args.pair,args.canonical_output)
    else:ap.error('choose --bucket or --pair')


if __name__=='__main__':main()
