"""FP32 four-step A/B and original inventory oracle check; host only."""
import argparse
import gc
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort


def metric(a,b):
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel()
    return dict(finite=bool(np.isfinite(b).all()),cosine=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)),
        relative_rmse=float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-30)),max_abs=float(np.max(np.abs(a-b))))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('bucket',type=int);args=ap.parse_args()
    root=Path(__file__).resolve().parent;project=root.parent.parent;b=args.bucket;d=root/'buckets'/str(b)
    raw=project/('research_20261107/bucket_inventory_2to5s/build_%d/softplus.onnx'%b)
    if not raw.exists():raw=root/'sources'/str(b)/'softplus.onnx'
    candidate=d/('compact_bank%d.onnx'%b)
    oracle=project/('research_20261107/bucket_inventory_2to5s/build_%d/oracle_cases.npz'%b)
    keys=['t','x','text_condition','speech_condition','guidance_scale','pad_mask']
    with np.load(str(oracle)) as z:
        cases=[]
        for i in range(3):
            base=[z['c%d_'%i+k].copy() for k in keys];mask=base[5].reshape(-1)
            assert np.isfinite(mask).all() and np.isin(mask,[0,1]).all(),'invalid oracle mask'
            tval=int(np.count_nonzero(mask));assert 0<tval<=b
            assert (mask[:tval]==1).all() and (mask[tval:]==0).all(),'oracle mask must be a contiguous valid prefix'
            if 'c%d_T_val'%i in z:assert int(z['c%d_T_val'%i].reshape(-1)[0])==tval
            cases.append((base,tval,z['c%d_expected'%i].copy()))
    times=np.asarray([0,.5*.25/(1-.5*.25),.5*.5/(1-.5*.5),.5*.75/(1-.5*.75),1],np.float32)
    results={};common_feeds=[];stock=[]
    for label,path in [('raw',raw),('compact',candidate)]:
        so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1
        so.enable_cpu_mem_arena=False;so.enable_mem_pattern=False;so.log_severity_level=3
        sess=ort.InferenceSession(str(path),so,providers=['CPUExecutionProvider']);names=[v.name for v in sess.get_inputs()]
        assert len(names)==6
        execute=lambda feed:sess.run(None,dict(zip(names,feed)))[0]
        rows=[]
        for i,(base,tval,expected) in enumerate(cases):
            y=execute(base)
            if label=='compact':stock.append(metric(expected[:,:tval],y[:,:tval]))
            x=base[1].copy();teacher=[];feeds=[]
            for step in range(4):
                feed=list(base);feed[0]=times[step:step+1];feed[1]=x.copy()
                if label=='raw':feeds.append([a.copy() for a in feed])
                v=execute(feed);x[:,:tval]+=(times[step+1]-times[step])*v[:,:tval]
            if label=='raw':common_feeds.append(feeds)
            teacher=[execute(feed) for feed in common_feeds[i]]
            rows.append(dict(teacher=teacher,final=x.copy()))
        results[label]=rows;del sess;gc.collect()
    checks=[]
    for i,(_,tval,_) in enumerate(cases):
        checks.append(dict(T=tval,teacher=[metric(a[:,:tval],b[:,:tval]) for a,b in zip(results['raw'][i]['teacher'],results['compact'][i]['teacher'])],
                          final=metric(results['raw'][i]['final'][:,:tval],results['compact'][i]['final'][:,:tval])))
    all_metrics=stock+[x for row in checks for x in row['teacher']+[row['final']]]
    passed=all(m['finite'] and m['relative_rmse']<1e-5 for m in all_metrics)
    report=dict(frames=b,raw_source=str(raw),candidate=str(candidate),stock_oracles=stock,four_step=checks,
        length_source='actual contiguous pad_mask, checked against T_val when present',
        synthetic_input=True,quality_review_completed=False,passed=passed)
    (d/'fp32_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if not passed:raise RuntimeError('FP32 graph equivalence failed')


if __name__=='__main__':main()
