"""Full ZipVoice cross-bucket sharing gate, before any SDK integration."""
import ctypes
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
import numpy as np

sys.path.insert(0,'/path/to/board-tts')
import rknn_pool as rp
sys.path.insert(0,'/path/to/board-tts/research_20261109/compact_relpos_test')
from validate_board import metrics,query_memory,process_memory,trace


class Extend(ctypes.Structure):
    _fields_=[('ctx',ctypes.c_uint64),('real_model_offset',ctypes.c_int32),('real_model_size',ctypes.c_uint32),
              ('model_buffer_fd',ctypes.c_int32),('model_buffer_flags',ctypes.c_uint32),('reserved',ctypes.c_uint8*112)]


class SharedContext(rp.SharedRKNN):
    def __init__(self,path,core,source=None,primary=None,flags=0):
        print('CONTEXT_BEGIN',Path(path).name,core,'source',bool(source),'dup',bool(primary),flush=True)
        if primary is not None and source is None:
            super().__init__(path,core_mask=1<<core,primary=primary)
            print('CONTEXT_DUP_DONE',core,flush=True);return
        self.lib=rp.lib();self.ctx=ctypes.c_uint64(0);self.path=str(path)
        ext=Extend();ext.ctx=source.ctx.value if source else 0
        value=flags|(0x20 if source else 0)
        rc=self.lib.rknn_init(ctypes.byref(self.ctx),ctypes.cast(ctypes.c_char_p(self.path.encode()),ctypes.c_void_p),0,value,
                              ctypes.byref(ext) if source else None)
        print('CONTEXT_INIT_DONE',Path(path).name,core,rc,flush=True)
        if rc:raise RuntimeError('shared rknn_init '+str(path)+' rc='+str(rc))
        try:
            assert self.lib.rknn_set_core_mask(self.ctx,1<<core)==0
            io=rp.InOutNum();assert self.lib.rknn_query(self.ctx,0,ctypes.byref(io),ctypes.sizeof(io))==0
            self.n_in=io.n_input;self.n_out=io.n_output;self.in_dims=[];self.out_dims=[]
            for command,count,rows in [(1,self.n_in,self.in_dims),(2,self.n_out,self.out_dims)]:
                for i in range(count):
                    a=rp.TensorAttr();a.index=i
                    assert self.lib.rknn_query(self.ctx,command,ctypes.byref(a),ctypes.sizeof(a))==0
                    rows.append(list(a.dims)[:a.n_dims])
        except BaseException:self.release();raise


def positions(root,frames,prefix='external'):
    position_file=root/('%s%d.positions.json'%(prefix,frames))
    if not position_file.exists():return []
    meta=json.loads(position_file.read_text())
    raw=np.fromfile(root/('%s%d.positions.f32'%(prefix,frames)),dtype='<f4');arrays=[];offset=0
    for row in meta['inputs']:
        n=row['elements'];arrays.append(raw[offset:offset+n].reshape(row['shape']));offset+=n
    return arrays


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--union',action='store_true');ap.add_argument('--prefix',default='union')
    ap.add_argument('--donor',default='union_donor.rknn');args=ap.parse_args()
    root=Path(__file__).resolve().parent;result=dict(before=process_memory(),cases={},cross_core={},concurrent=[])
    test_lock=(root/'.npu_test.lock').open('a');fcntl.flock(test_lock,fcntl.LOCK_EX)
    pools={};extra={};names=['t','x','text_condition','speech_condition','guidance_scale','pad_mask'];donor=None
    try:
        if args.union:
            donor=SharedContext(root/args.donor,0,flags=0x200)
            result['donor']=dict(process=process_memory(),note='weight-only donor: mirror SDK, do not query or bind internal workspace')
        for frames,name in [(512,'master512.rknn'),(768,'slave768.rknn')]:
            if args.union:name='%s%d.rknn'%(args.prefix,frames)
            extra[frames]=positions(root,frames,args.prefix if args.union else 'external')
            source=donor if args.union else pools[512][0] if frames==768 else None
            pool=[];pools[frames]=pool
            for core in range(3):
                pool.append(SharedContext(root/name,core,source=source,primary=pool[0] if pool and source is None else None))
            assert pool[0].n_in==6+len(extra[frames]) and pool[0].n_out==1
            print('BEFORE_MEMORY',frames,flush=True)
            result['memory%d'%frames]=dict(process=process_memory(),query=query_memory(pool[0]))
            print('AFTER_MEMORY',frames,flush=True)
            z=np.load(str(root/('oracle%d.npz'%frames)))
            entries=[]
            for i in range(3):
                print('ORACLE_BEGIN',frames,i,flush=True)
                feed=[z['c%d_'%i+n] for n in names];ref=z['c%d_expected'%i]
                y=pool[0].run(*feed,*extra[frames]);m=metrics(ref,y)
                print('ORACLE_CASE',frames,i,m,flush=True)
                entries.append(dict(T=int(z['c%d_T_val'%i]),metrics=m))
                assert m['finite'] and m['cosine']>=.999 and m['relative_rmse']<=.05,m
            result['cases'][str(frames)]=entries
            print('ORACLE_OK',frames,entries,flush=True)
            capture=(Path('/path/to/board-tts/research_20261107/int8_validation_20261107/capture_fp16') if frames==512
                     else Path('/path/to/board-tts/research_20261109/compact_relpos_opt_v2/capture_768'))
            meta=json.loads((capture/'capture_meta.json').read_text());target=slice(meta['P'],meta['T'])
            label='attention16_restore_single' if frames==512 else 'b768_attention_restore_single'
            ref=np.load('/path/to/board-tts/research_20261109/compact_relpos_opt_v2/results/'+label+'_outputs.npz')
            feeds=[trace(capture/('step_%d.f32'%i),frames) for i in range(4)]
            teacher=[pool[0].run(*feed,*extra[frames]) for feed in feeds]
            x=feeds[0][1].copy()
            for i in range(4):
                feed=list(feeds[i]);feed[1]=x
                v=pool[0].run(*feed,*extra[frames])
                x[:,:meta['T']]+=(meta['times'][i+1]-meta['times'][i])*v[:,:meta['T']]
            delta=dict(teacher=[metrics(a[:,target],b[:,target]) for a,b in zip(ref['teacher'],teacher)],
                       final=metrics(ref['final'][:,target],x[:,target]))
            assert all(m['finite'] and m['relative_rmse']<.01 for m in delta['teacher']+[delta['final']]),delta
            result['fp16_delta%d'%frames]=delta
            print('FOUR_STEP_FP16_DELTA',frames,delta['final'],flush=True)
        # Each core serial vs concurrent with different buckets and inputs.
        cases=[]
        for frames,i in [(512,0),(768,1),(512,2),(768,2)]:
            z=np.load(str(root/('oracle%d.npz'%frames)))
            cases.append((frames,[z['c%d_'%i+n] for n in names]))
        sensitive=Path('/path/to/board-tts/research_20261109/compact_relpos_opt_v2/diag7/capture/step_1.f32')
        cases.append((512,trace(sensitive,512)))
        serial=[]
        for core in range(3):
            serial.append([pools[b][core].run(*feed,*extra[b]) for b,feed in cases])
        result['cross_core']={str(i):[metrics(serial[0][i],serial[c][i]) for c in range(3)] for i in range(len(cases))}
        with ThreadPoolExecutor(max_workers=3) as executor:
            for rotation in range(len(cases)):
                barrier=threading.Barrier(4)
                def job(core):
                    index=(core+rotation)%len(cases);b,feed=cases[index];barrier.wait()
                    return core,index,pools[b][core].run(*feed,*extra[b])
                jobs=[executor.submit(job,c) for c in range(3)];barrier.wait()
                for task in jobs:
                    c,i,y=task.result();exact=np.array_equal(y,serial[c][i])
                    result['concurrent'].append(dict(core=c,case=i,exact=bool(exact),max_abs=float(np.max(np.abs(y-serial[c][i])))))
                    assert exact,'shared context concurrent difference'
        result['after_runs']=process_memory();result['passed']=True
    except BaseException as e:
        result.update(passed=False,error=repr(e));raise
    finally:
        for b in sorted(pools,reverse=True):
            for ctx in reversed(pools[b]):ctx.release()
        if donor:donor.release()
        result['after_destroy']=process_memory()
        (root/(args.prefix+'_board_validation.json' if args.union else 'shared_board_validation.json')).write_text(json.dumps(result,indent=2))
        print('FINAL',json.dumps({k:v for k,v in result.items() if k not in ['cases','cross_core','concurrent']}),flush=True)


if __name__=='__main__':main()
