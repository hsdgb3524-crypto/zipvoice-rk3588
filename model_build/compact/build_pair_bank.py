"""One common parameter bank, bucket-private static compact RELPOS tables.

Keep the six-input optimized FP16 graph. Resolve Slice infinity sentinels from
known static dimensions before compilation, and remove exact identity slices.
"""
import argparse
import copy
import gc
import hashlib
import json
import re
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper,numpy_helper


sys.setrecursionlimit(20000)
ap=argparse.ArgumentParser(description='Prepare one paired bank; no RKNN compilation or deployment.')
ap.add_argument('--sources-json',type=Path,required=True,help='JSON object: bucket -> restored compact ONNX path')
ap.add_argument('--buckets',type=int,nargs=2,required=True)
ap.add_argument('--out-dir',type=Path,required=True)
ap.add_argument('--helper-dir',type=Path,default=Path(__file__).resolve().parent.parent/'compact_relpos_opt_v2')
ap.add_argument('--expected-shared-fp16-mib',type=float,default=224.9296875)
ap.add_argument('--private-node-pattern',help='Keep large matrices used by matching node names bucket-private')
args=ap.parse_args()
frames_list=sorted(args.buckets)
if len(set(frames_list))!=2 or any(b<=0 for b in frames_list):
    ap.error('select exactly two distinct positive buckets')
config_path=args.sources_json.resolve();config=json.loads(config_path.read_text())
sources={}
for frames in frames_list:
    value=Path(config[str(frames)])
    sources[frames]=(value if value.is_absolute() else config_path.parent/value).resolve(strict=True)
root=args.out_dir.resolve()
for name in ['compact_bank_donor.onnx','compact_bank.prepare.json',
             *('compact_bank%d.onnx'%b for b in frames_list)]:
    if (root/name).exists():raise FileExistsError(root/name)
root.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(args.helper_dir.resolve()));from rewrite_tiled import clean
bank_nodes=[];bank_inputs=[];bank_outputs=[];bank_inits={};opsets=None;ir=None;report={}
shared_key_set=None
for frames in frames_list:
    out=root/('compact_bank%d.onnx'%frames);assert not out.exists()
    m=onnx.shape_inference.infer_shapes(onnx.load(str(sources[frames])));g=m.graph
    position_names=[t.name for t in g.initializer if t.name.startswith('tiled_relpos_') and t.name.endswith('_pe')]
    if len(position_names)!=16:
        raise ValueError('expected 16 named tiled RELPOS coefficient tensors; audit renamed/changed graph first')
    if any(t.name.startswith('shared_matrix_') or t.name.startswith('B%d__'%frames) for t in g.initializer):
        raise ValueError('source is already bank-prefixed; use the restored compact source graph')
    shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.input,*g.value_info,*g.output]}
    tensors={t.name:t for t in g.initializer};added=[];aliases={};remove=set();fixed=0;identity=0
    def array(name):
        return numpy_helper.to_array(tensors[name])
    for n in g.node:
        if n.op_type!='Slice' or len(n.input)<3 or n.input[1] not in tensors or n.input[2] not in tensors:continue
        dims=shapes.get(n.input[0]);starts=array(n.input[1]).astype(np.int64);ends=array(n.input[2]).astype(np.int64).copy()
        axes=array(n.input[3]).astype(np.int64) if len(n.input)>3 else np.arange(len(starts),dtype=np.int64)
        steps=array(n.input[4]).astype(np.int64) if len(n.input)>4 else np.ones(len(starts),np.int64)
        if dims is None or not all(d>0 for d in dims):continue
        changed=False
        for i,(axis,step) in enumerate(zip(axes,steps)):
            size=dims[int(axis)%len(dims)]
            if ends[i]>2**60 and step>0:ends[i]=size;changed=True
            elif ends[i]<-(2**60) and step<0:ends[i]=-size-1;changed=True
        if changed:
            name=n.name+'__finite_ends'
            added.append(numpy_helper.from_array(ends,name));n.input[2]=name;fixed+=1
        if all(int(start)==0 and int(end)>=dims[int(axis)%len(dims)] and int(step)==1
               for start,end,axis,step in zip(starts,ends,axes,steps)):
            if not any(o.name in n.output for o in g.output):
                aliases[n.output[0]]=n.input[0];remove.add(n.name);identity+=1
    def resolve(name):
        while name in aliases:name=aliases[name]
        return name
    for n in g.node:
        for i,name in enumerate(n.input):n.input[i]=resolve(name)
    nn,ii=clean([n for n in g.node if n.name not in remove],list(g.initializer)+added,g.output)
    del g.node[:];g.node.extend(nn);del g.initializer[:];g.initializer.extend(ii);del g.value_info[:]
    forced_private={x for n in g.node if args.private_node_pattern and re.search(args.private_node_pattern,n.name)
                    for x in n.input}
    rename={};kept={};shared_bytes=0;private_bytes=0;keys=set();forced_bytes=0
    for t in g.initializer:
        original=t.name;t.name='';t.doc_string='';key=hashlib.sha256(t.SerializeToString()).hexdigest()
        is_position=original.startswith('tiled_relpos_') and original.endswith('_pe')
        eligible=t.data_type==onnx.TensorProto.FLOAT and len(t.dims)>=2 and len(t.raw_data)>=65536 and not is_position
        if eligible and original in forced_private:forced_bytes+=len(t.raw_data)
        share=eligible and original not in forced_private
        if share:
            name='shared_matrix_'+key;shared_bytes+=len(t.raw_data);keys.add(key)
        else:
            key=hashlib.sha256(original.encode()+b'\0'+t.SerializeToString()).hexdigest()
            name='B%d__private_'%frames+key;private_bytes+=len(t.raw_data)
        rename[original]=name;t.name=name
        if name in kept:assert kept[name].SerializeToString()==t.SerializeToString()
        else:kept[name]=copy.deepcopy(t)
    if abs(shared_bytes/2/1048576-args.expected_shared_fp16_mib)>1e-8:
        raise ValueError('unexpected shared parameter volume; audit source/checkpoint before compiling')
    if shared_key_set is not None and keys!=shared_key_set:
        raise ValueError('the two source graphs do not contain the same common matrix content hashes')
    shared_key_set=keys
    prefix='B%d__'%frames
    def renamed(name):return rename.get(name,prefix+name) if name else ''
    for n in g.node:
        n.name=prefix+n.name
        for i,name in enumerate(n.input):n.input[i]=renamed(name)
        for i,name in enumerate(n.output):n.output[i]=renamed(name)
    for values in [g.input,g.output]:
        for v in values:v.name=renamed(v.name)
    del g.initializer[:];g.initializer.extend(kept[n] for n in sorted(kept))
    onnx.checker.check_model(m);onnx.save(m,out)
    report[str(frames)]=dict(source=str(sources[frames]),source_sha256=hashlib.sha256(sources[frames].read_bytes()).hexdigest(),
        model=str(out),finite_slices=fixed,shared_matrix_count=len(keys),
        identity_slices_removed=identity,shared_fp16_mib=shared_bytes/2/1048576,private_raw_bytes=private_bytes,
        forced_private_fp16_mib=forced_bytes/2/1048576,private_node_pattern=args.private_node_pattern,
        inputs=len(g.input),outputs=len(g.output),onnx_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    print('STATIC_COMPACT_GRAPH',frames,report[str(frames)],flush=True)
    opsets=opsets or m.opset_import;ir=ir or m.ir_version
    for t in g.initializer:
        if t.name in bank_inits:assert bank_inits[t.name].SerializeToString()==t.SerializeToString(),t.name
        else:bank_inits[t.name]=copy.deepcopy(t)
    bank_nodes.extend(copy.deepcopy(list(g.node)));bank_inputs.extend(copy.deepcopy(list(g.input)));bank_outputs.extend(copy.deepcopy(list(g.output)))
    del m;gc.collect()
g=helper.make_graph(bank_nodes,'zipvoice_compact_weight_bank',bank_inputs,bank_outputs,[bank_inits[k] for k in sorted(bank_inits)])
m=helper.make_model(g,opset_imports=opsets);m.ir_version=ir
out=root/'compact_bank_donor.onnx';assert not out.exists();onnx.checker.check_model(m);onnx.save(m,out)
(root/'compact_bank.prepare.json').write_text(json.dumps(report,indent=2))
print('STATIC_COMPACT_BANK_READY',out.stat().st_size,len(bank_inputs),len(bank_outputs),flush=True)
