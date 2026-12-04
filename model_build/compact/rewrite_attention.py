"""Keep exact row-wise attention in the same query blocks as tiled RELPOS."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper,numpy_helper
from rewrite_tiled import clean


def main():
    sys.setrecursionlimit(12000)
    ap=argparse.ArgumentParser();ap.add_argument('source');ap.add_argument('output')
    ap.add_argument('--restore-weights',action='store_true')
    args=ap.parse_args();out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    m=onnx.shape_inference.infer_shapes(onnx.load(args.source));g=m.graph
    shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.input,*g.value_info,*g.output]}
    prod={o:n for n in g.node for o in n.output};users=defaultdict(list);inits={x.name:x for x in g.initializer}
    for n in g.node:
        for x in n.input:users[x].append(n)
    additions=[];constants=[];rows=[];matmuls=0
    def const(name,value):
        constants.append(numpy_helper.from_array(np.asarray(value,np.int64),name));return name
    def reshape(x,shape,name,output=None):
        y=output or name+'_out'
        additions.append(helper.make_node('Reshape',[x,const(name+'_shape',shape)],[y],name=name));return y
    def static_array(name):
        if name in inits:return numpy_helper.to_array(inits[name])
        n=prod.get(name)
        if n is not None and n.op_type=='Constant':
            for a in n.attribute:
                if a.name=='value':return numpy_helper.to_array(a.t)
        raise ValueError('Expected constant '+name)
    outputs=[n for n in g.node if n.name.startswith('tiled_relpos_') and n.name.endswith('_output')]
    assert len(outputs)==16
    for index,pos in enumerate(outputs):
        h,count,chunk,t=shapes[pos.input[0]]
        assert shapes[pos.output[0]]==[h,1,t,t] and count*chunk==t
        assert len(users[pos.output[0]])==1
        add=users[pos.output[0]][0];assert add.op_type=='Add'
        content=next(x for x in add.input if x!=pos.output[0]);qk=prod[content]
        assert qk.op_type=='MatMul'
        qshape=shapes[qk.input[0]];kshape=shapes[qk.input[1]]
        assert qshape[:3]==[h,1,t] and kshape==[h,1,qshape[-1],t]
        qk.input[0]=reshape(qk.input[0],[h,count,chunk,qshape[-1]],'attn_tile_%02d_query'%index)
        inits[pos.input[1]].CopyFrom(numpy_helper.from_array(np.asarray([h,count,chunk,t],np.int64),pos.input[1]))
        tracked={content,pos.output[0]};queue=list(tracked);visited=set();local_values=0
        while queue:
            name=queue.pop(0)
            for node in users.get(name,[]):
                if node.name in visited:continue
                visited.add(node.name)
                if node.op_type=='MatMul':
                    assert node.input[0] in tracked and node.input[1] not in tracked,node.name
                    vshape=shapes[node.input[1]];original=shapes[node.output[0]]
                    assert vshape[1:3]==[1,t] and original[1:3]==[1,t],(node.name,vshape,original)
                    old=node.output[0];node.output[0]=old+'__query_blocks'
                    reshape(node.output[0],original,'attn_tile_%02d_value_%02d'%(index,local_values),old)
                    local_values+=1;matmuls+=1
                    continue
                assert node.op_type in ['Add','Sub','Mul','Div','Cast','Identity','Softmax','Slice'],(node.name,node.op_type)
                if node.op_type=='Slice':
                    axes=static_array(node.input[3]) if len(node.input)>3 else np.arange(len(static_array(node.input[1])))
                    assert set(axes.tolist()) <= {0},(node.name,axes)
                if node.op_type=='Softmax':
                    axis=next((a.i for a in node.attribute if a.name=='axis'),-1)
                    assert axis in [-1,3],axis
                    if args.restore_weights:
                        original=shapes[node.output[0]];old=node.output[0];node.output[0]=old+'__query_blocks'
                        reshape(node.output[0],original,'attn_tile_%02d_restore'%index,old)
                        continue
                for x in node.input:
                    if x in tracked:continue
                    shape=shapes.get(x)
                    if shape and len(shape)==4 and shape[-2:]==[t,t]:
                        assert x in [content,pos.output[0]],(node.name,x,shape)
                    # Existing key masks are [1,1,T], which broadcast unchanged.
                    if shape and len(shape)==4 and shape[-2:]==[t,1]:
                        node.input[list(node.input).index(x)]=reshape(x,[shape[0],count,chunk,1],node.name.replace('/','_')+'_mask')
                for x in node.output:
                    assert shapes[x][-2:]==[t,t],(node.name,shapes[x])
                    tracked.add(x);queue.append(x)
        if not args.restore_weights:assert local_values==3,(index,local_values)
        rows.append(dict(layer=index,frames=t,chunk=chunk,blocks=count,value_matmuls=local_values))
    nn,ii=clean(list(g.node)+additions,list(g.initializer)+constants,g.output)
    del g.node[:];g.node.extend(nn);del g.initializer[:];g.initializer.extend(ii);del g.value_info[:]
    onnx.checker.check_model(m);onnx.save(m,out)
    report=dict(source=args.source,output=str(out),restore_weights=args.restore_weights,layers=rows,value_matmuls=matmuls,
                bytes=out.stat().st_size,formula_preserved=True)
    out.with_suffix('.rewrite.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
