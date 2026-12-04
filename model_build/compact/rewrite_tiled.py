"""Exact blockwise RELPOS. No approximation, no change to Euler steps or masking."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def clean(nodes, initializers, outputs):
    producer={o:i for i,n in enumerate(nodes) for o in n.output}
    alive=set();todo=[o.name for o in outputs]
    while todo:
        x=todo.pop()
        if x not in producer or producer[x] in alive:continue
        i=producer[x];alive.add(i);todo.extend(x for x in nodes[i].input if x)
    order=[];seen=set()
    def visit(i):
        if i in seen:return
        seen.add(i)
        for x in nodes[i].input:
            if x in producer:visit(producer[x])
        order.append(i)
    for i in sorted(alive):visit(i)
    result=[nodes[i] for i in order]
    used={x for n in result for x in n.input}|{o.name for o in outputs}
    return result,[x for x in initializers if x.name in used]


def main():
    sys.setrecursionlimit(12000)
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('output')
    ap.add_argument('--chunk',type=int,default=16)
    ap.add_argument('--mode',choices=['pad','flat','split'],default='pad')
    ap.add_argument('--per-t',help='JSON object: sequence length -> [chunk, mode]')
    args=ap.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    m=onnx.shape_inference.infer_shapes(onnx.load(args.source));g=m.graph
    shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.input,*g.output,*g.value_info]}
    prod={o:n for n in g.node for o in n.output};cons=defaultdict(list)
    for n in g.node:
        for x in n.input:cons[x].append(n)
    plan=[]
    for ge in [n for n in g.node if n.op_type=='GatherElements']:
        flat=prod[ge.input[0]];mm=prod[flat.input[0]]
        assert flat.op_type=='Reshape' and mm.op_type=='MatMul'
        assert len(cons[ge.output[0]])==1
        after=cons[ge.output[0]][0]
        assert after.op_type=='Reshape'
        plan.append((ge,flat,mm,after))
    assert len(plan)==16
    want=sorted({mm.input[1] for _,_,mm,_ in plan})
    pe_outputs=[helper.make_tensor_value_info(n,onnx.TensorProto.FLOAT,shapes[n]) for n in want]
    pn,pi=clean(list(g.node),list(g.initializer),pe_outputs)
    init_names={x.name for x in pi};produced={o for n in pn for o in n.output}
    assert not ({x for n in pn for x in n.input if x}-init_names-produced), 'PE depends on runtime inputs'
    pm=helper.make_model(helper.make_graph(pn,'constant_positions',[],pe_outputs,pi),opset_imports=m.opset_import)
    pm.ir_version=m.ir_version;onnx.checker.check_model(pm)
    so=ort.SessionOptions();so.intra_op_num_threads=1;so.log_severity_level=3
    session=ort.InferenceSession(pm.SerializeToString(),so,providers=['CPUExecutionProvider'])
    values=dict(zip(want,session.run(want,{})));del session,pm
    selection=json.loads(args.per_t) if args.per_t else {}
    remove=set();nodes=[];inits=[];rows=[]
    for index,(ge,flat,mm,after) in enumerate(plan):
        pe=values[mm.input[1]];h,b,d,width=pe.shape;t=(width+1)//2
        assert b==1 and shapes[mm.input[0]]==[h,1,t,d]
        chunk,mode=selection.get(str(t),[args.chunk,args.mode]);chunk=int(chunk)
        assert t%chunk==0 and chunk>=2
        count=t//chunk;length=t+chunk-1;tag='tiled_relpos_%02d'%index
        table=np.concatenate([pe[...,t-i-chunk:2*t-1-i] for i in range(0,t,chunk)],axis=1)
        assert table.shape==(h,count,d,length)
        def const(label,value,dtype=np.int64):
            name=tag+'_'+label;inits.append(numpy_helper.from_array(np.asarray(value,dtype=dtype),name));return name
        def op(kind,inputs,label,**kwargs):
            name=tag+'_'+label;nodes.append(helper.make_node(kind,inputs,[name],name=name,**kwargs));return name
        def reshape(x,shape,label):return op('Reshape',[x,const(label+'_shape',shape)],label)
        def sliced(x,start,end,axis,label):
            return op('Slice',[x,const(label+'_start',[start]),const(label+'_end',[end]),const(label+'_axis',[axis])],label)
        c=const('pe',table,np.float32)
        p=reshape(mm.input[0],[h,count,chunk,d],'p')
        y=op('MatMul',[p,c],'mm')
        if mode=='split':
            parts=[]
            for offset in range(0,chunk,8):
                size=min(8,chunk-offset);end=min(chunk,offset+size+1);subtag='sub%d_'%offset
                v=sliced(y,offset,end,2,subtag+'rows')
                v=reshape(v,[h,count,1,(end-offset)*length],subtag+'flat')
                start=chunk-1-offset
                v=sliced(v,start,start+size*(length-1),3,subtag+'range')
                v=reshape(v,[h,count,size,length-1],subtag+'grid')
                v=sliced(v,0,t,3,subtag+'columns');parts.append(v)
            y=op('Concat',parts,'concat',axis=2)
        elif mode=='pad':
            y=op('Pad',[y,const('pads',[0,0,0,1,0,0,0,0])],'pad')
            y=reshape(y,[h,count,length+1,chunk],'reshape_a')
            y=sliced(y,1,length+1,2,'slice_a')
            y=reshape(y,[h,count,chunk,length],'reshape_b')
            y=sliced(y,0,t,3,'slice_b')
        else:
            assert mode=='flat'
            y=reshape(y,[h,count,1,chunk*length],'reshape_a')
            y=sliced(y,chunk-1,chunk-1+chunk*(length-1),3,'slice_a')
            y=reshape(y,[h,count,chunk,length-1],'reshape_b')
            if length-1!=t:y=sliced(y,0,t,3,'slice_b')
        nodes.append(helper.make_node('Reshape',[y,const('output_shape',[h,1,t,t])],after.output,name=tag+'_output'))
        remove.update(n.name for n in [ge,flat,mm,after])
        rows.append(dict(layer=index,t=t,chunk=chunk,mode=mode,fp16_position_bytes=table.size*2,
                         expanded_fp16_position_bytes=h*t*d*t*2))
    nn,ii=clean([n for n in g.node if n.name not in remove]+nodes,list(g.initializer)+inits,g.output)
    del g.node[:];g.node.extend(nn);del g.initializer[:];g.initializer.extend(ii);del g.value_info[:]
    onnx.checker.check_model(m);onnx.save(m,out)
    report=dict(source=args.source,output=str(out),nodes=len(nn),bytes=out.stat().st_size,layers=rows,
                exact_blockwise_rewrite=True,dynamic_t=False,
                sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    out.with_suffix('.rewrite.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
