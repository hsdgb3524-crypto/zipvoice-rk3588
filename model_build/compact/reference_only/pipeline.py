"""Resumable serial graph/model builds. Run only on the build host, not the board."""
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent
TOOLS=PROJECT/'research_20261109/bucket_extension_handoff'
V2=ROOT.parent/'compact_relpos_opt_v2'
V3=ROOT.parent/'compact_relpos_share_v3'
EXT=ROOT.parent/'bucket_ext_4'
PY=PROJECT/'.venv-rknn/bin/python'
PAIRS=[(576,832),(640,896),(768,1024),(448,704),(512,704),(576,768),
       (640,832),(704,896),(768,960),(512,768),(704,960)]
STOCK=list(range(448,1025,64))
ENV=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
state=dict(started=time.time(),pid=os.getpid(),status='running',completed=[])


def save(**extra):
    state.update(extra);tmp=ROOT/'progress.tmp';tmp.write_text(json.dumps(state,indent=2))
    tmp.replace(ROOT/'progress.json')


def run(label,args,reuse_marker=True):
    marker=ROOT/'logs'/(label+'.ok.json');log=marker.with_suffix('.log')
    if marker.exists() and reuse_marker:return
    save(stage=label,command=[str(x) for x in args]);print('START',label,flush=True)
    start=time.monotonic()
    attempt=0
    while True:
        if log.exists():
            log.rename(log.with_name(log.name+'.previous_'+str(time.time_ns())))
        if Path(str(args[1])).name in ['compile_shared.py','compile_guarded.py']:wait_for_host_memory(label)
        with log.open('w') as out:
            p=subprocess.run([str(x) for x in args],cwd=PROJECT,env=ENV,stdout=out,stderr=subprocess.STDOUT)
        if not p.returncode:break
        tail=log.read_text(errors='replace')[-2400:]
        # Retry only the explicit pre-build guard; never retry numerical/build failures.
        guarded_low_memory='less than 6 GiB free' in tail or 'less than 5.5 GiB free (bounded compiler)' in tail
        if Path(str(args[1])).name not in ['compile_shared.py','compile_guarded.py'] or not guarded_low_memory or Path(str(args[3])).exists():
            raise RuntimeError('%s returned %d; %s'%(label,p.returncode,log))
        attempt+=1;save(stage='waiting_for_host_memory',pending_stage=label,memory_guard_attempts=attempt)
        time.sleep(20)
    marker.write_text(json.dumps(dict(seconds=time.monotonic()-start,log=str(log))))
    state['completed'].append(label);save();print('DONE',label,round(time.monotonic()-start,2),flush=True)


def wait_for_host_memory(label):
    while True:
        available=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        if available>=int(5.75*1024*1024):
            save(stage=label,host_mem_available_kib=available);return
        save(stage='waiting_for_host_memory',pending_stage=label,host_mem_available_kib=available)
        time.sleep(20)


def link(src,dst):
    if dst.exists():
        if sha(src)!=sha(dst):raise ValueError('artifact collision '+str(dst))
        return
    os.link(src,dst)


def expected_config(slave):
    cfg=dict(target_platform='rk3588',optimization_level=3,single_core_mode=True,
             enable_flash_attention=False,remove_reshape=False,compress_weight=False,model_pruning=False)
    if slave:cfg['remove_weight']=True
    return cfg


def check_report(report,source,slave):
    if not report.get('passed') or report.get('config')!=expected_config(slave) or report.get('do_quantization') is not False:
        raise ValueError('invalid compile report config or status')
    if Path(report['source']).resolve()!=Path(source).resolve():raise ValueError('compile report source path mismatch')
    if 'source_sha256' in report and report['source_sha256']!=sha(source):raise ValueError('compile report source SHA mismatch')


def reusable_compile(model,graph,slave):
    report=model.with_suffix('.build.json')
    if not model.exists() or not graph.exists() or not report.exists():return False
    data=json.loads(report.read_text())
    # Missing legacy configuration is a reason to compile a fresh controlled artifact.
    if data.get('config')!=expected_config(slave) or data.get('do_quantization') is not False or not data.get('passed'):return False
    check_report(data,graph,slave)
    if 'model_sha256' in data and data['model_sha256']!=sha(model):raise ValueError('reuse model hash mismatch')
    return True


def check_existing_model(source,out,slave):
    report_path=out.with_suffix('.build.json')
    if not report_path.exists():raise ValueError('unaccounted existing model '+str(out))
    report=json.loads(report_path.read_text());check_report(report,source,slave)
    model_hash=sha(out);source_hash=sha(source)
    if 'model_sha256' in report and report['model_sha256']!=model_hash:raise ValueError('compile report model SHA mismatch')
    metadata_path=out.parent/'models.json'
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if 'onnx_sha256' in metadata and metadata['onnx_sha256']!=source_hash:raise ValueError('existing model metadata source SHA mismatch')
    key='consumer_sha256' if slave else ('donor_sha256' if out.name=='compact_bank_donor.rknn' else 'standalone_sha256')
    if key in metadata and metadata[key]!=model_hash:raise ValueError('existing model metadata SHA mismatch')
    sidecar=out.with_suffix('.legacy_identity.json')
    identity=dict(kind='verified-adoption',note='Hashes recorded at adoption, not historical compile hashes',
                  source=str(Path(source).resolve()),source_sha256=source_hash,model_sha256=model_hash,
                  report_sha256=sha(report_path),config=expected_config(slave))
    if 'source_sha256' in report and 'model_sha256' in report:return
    if sidecar.exists():
        if json.loads(sidecar.read_text())!=identity:raise ValueError('legacy identity changed '+str(out))
        return
    # Legacy reports do not prove historical bytes; require existing metadata or
    # a passed pair proof tied to donor hash before recording current identity.
    bucket_adoption=(metadata.get('onnx_sha256')==source_hash and metadata.get(key)==model_hash)
    proof_path=out.parent/'board_validation.json'
    pair_adoption=(key=='donor_sha256' and metadata.get(key)==model_hash and proof_path.exists()
                   and json.loads(proof_path.read_text()).get('passed') is True)
    if not (bucket_adoption or pair_adoption):raise ValueError('legacy model cannot be safely adopted '+str(out))
    tmp=sidecar.with_suffix('.tmp');tmp.write_text(json.dumps(identity,indent=2));tmp.replace(sidecar)


def compile_model(source,out,slave=False):
    if out.exists():
        check_existing_model(source,out,slave)
        return
    run('compile_'+out.parent.name+'_'+out.stem+'_'+sha(source)[:12],[PY,ROOT/'compile_guarded.py',source,out,*(['--slave'] if slave else [])])
    check_existing_model(source,out,slave)


def compact_source(b):
    overrides=ROOT/'source_overrides.json'
    if overrides.exists():
        mapping=json.loads(overrides.read_text())
        if str(b) in mapping:return Path(mapping[str(b)]).resolve(strict=True)
    known={512:V2/'attention16_restore_single.onnx',768:V2/'b768_attention_restore_single.onnx',
           704:EXT/'src/b704_restore.onnx',960:EXT/'src/b960_restore.onnx'}
    if b in known:return known[b]
    d=ROOT/'sources'/str(b);d.mkdir(parents=True,exist_ok=True)
    raw=PROJECT/('research_20261107/bucket_inventory_2to5s/build_%d/softplus.onnx'%b)
    if not raw.exists():
        raw=d/'softplus.onnx'
        if not raw.exists():
            run('export_%d'%b,[PY,PROJECT/'export_masked.py',b,d/'masked.onnx'])
            fold=d/'fold_shape_local.py'
            code=(PROJECT/'fold_shape_chain.py').read_text().replace('TMP = "/tmp/_fold_probe.onnx"','TMP = '+repr(str(d/'fold_probe.onnx')))
            code=re.sub(r'^(\s*)(\w+) = ort\.SessionOptions\(\)',
                lambda m:m.group(0)+'; '+m.group(2)+'.intra_op_num_threads = 2',code,flags=re.M)
            fold.write_text(code)
            run('fold_%d'%b,[PY,fold,d/'masked.onnx',d/'folded.onnx',b])
            run('softplus_%d'%b,[PY,PROJECT/'fix_softplus.py',d/'folded.onnx',raw,b])
    from_path=d/'position.onnx';restored=d/'restore.onnx'
    options={str(b):[32,'split'],str(b//2):[16,'split'],str(b//4):[8,'flat']}
    run('position_%d'%b,[PY,V2/'rewrite_tiled.py',raw,from_path,'--per-t',json.dumps(options)])
    run('attention_%d'%b,[PY,V2/'rewrite_attention.py',from_path,restored,'--restore-weights'])
    return restored


def bucket_models(b,prepared):
    d=ROOT/'buckets'/str(b);d.mkdir(parents=True,exist_ok=True)
    canonical=d/('compact_bank%d.onnx'%b);link(prepared,canonical)
    consumer=d/('consumer_%d.rknn'%b);standalone=d/('standalone_%d.rknn'%b)
    existing_info=d/'models.json'
    if existing_info.exists():
        recorded=json.loads(existing_info.read_text())
        if recorded.get('onnx_sha256')!=sha(canonical):raise ValueError('bucket metadata graph mismatch '+str(b))
        for key,path in [('consumer_sha256',consumer),('standalone_sha256',standalone)]:
            if path.exists() and recorded.get(key)!=sha(path):raise ValueError('bucket metadata model mismatch '+str(path))
    old_consumer=(V3/('compact_bank%d.rknn'%b) if b in [512,768] else EXT/'pair_704_960'/('compact_bank%d.rknn'%b))
    old_graph=old_consumer.with_suffix('.onnx')
    if b in [512,704,768,960] and reusable_compile(old_consumer,old_graph,True) and sha(old_graph)==sha(canonical):
        link(old_consumer,consumer)
        (d/'consumer_reused.json').write_text(json.dumps(dict(source=str(old_consumer),sha256=sha(consumer))))
    else:compile_model(canonical,consumer,True)
    old_solo={512:V2/'attention16_restore_single.rknn',768:V2/'b768_attention_restore_single.rknn'}.get(b)
    if old_solo and old_solo.exists():
        if b in (512,768):
            expected={512:'843599bebace3943613cb151c6f22f13166a1b0484b600254722ace71b3d122c',
                      768:'0869005bb3fe47026a1fc14956b544e3ea2f8f66e588c4f404610846b43cb376'}
            v3graph=V3/('compact_bank%d.onnx'%b)
            prep=json.loads((V3/'compact_bank.prepare.json').read_text())[str(b)]
            source=V2/('attention16_restore_single.onnx' if b==512 else 'b768_attention_restore_single.onnx')
            if sha(canonical)!=sha(v3graph) or prep['onnx_sha256']!=sha(canonical) or Path(prep['source']).resolve()!=source.resolve() or sha(old_solo)!=expected[b]:
                raise ValueError('old standalone provenance mismatch '+str(b))
            if 'source_sha256' in prep and prep['source_sha256']!=sha(source):raise ValueError('historical source hash mismatch')
        link(old_solo,standalone)
        (d/'standalone_reused.json').write_text(json.dumps(dict(source=str(old_solo),sha256=sha(standalone),
            historical_source_hash_recorded='source_sha256' in prep,source_sha256_at_verified_adoption=sha(source))))
    else:compile_model(canonical,standalone)

    info=dict(frames=b,onnx=str(canonical),onnx_sha256=sha(canonical),consumer=str(consumer),consumer_sha256=sha(consumer),
              standalone=str(standalone),standalone_sha256=sha(standalone),status='compiled_pending_board_validation')
    (d/'models.json').write_text(json.dumps(info,indent=2));save(bucket=b)
    # Never spend a large donor build on a rejected standalone graph.
    proof=d/'board_validation.json'
    while not proof.exists() or json.loads(proof.read_text()).get('schema_version')!=2:
        save(stage='awaiting_standalone_gate_%d'%b);time.sleep(10)
    if not json.loads(proof.read_text()).get('passed'):
        raise RuntimeError('standalone board gate rejected bucket %d; inspect board_validation.json'%b)


def main():
    lock=(PROJECT/'.zipvoice_rknn_compile.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (ROOT/'logs').mkdir(exist_ok=True);(ROOT/'sources').mkdir(exist_ok=True);save()
    fixed={'export_masked.py':'bf58d4df9da14a3d5b5c12c3541966e01df5dcf47b7a7d04c6c1278f55f89ac2',
           'fold_shape_chain.py':'02b044ca1d97af7f7695e8fb51ae9497e2701c43b6d6423d832cb1f451073174',
           'fix_softplus.py':'8a5f90e4f37a1aef5ab2b4d42b0a792bb46ffbe4b18b188804bbcc0944e3952a'}
    for name,digest in fixed.items():
        if sha(PROJECT/name)!=digest:raise ValueError('frozen source changed '+name)
    if sha(Path('/tmp/zv_ckpt/model.safetensors'))!='6a2580c60d47997be75e0b945740169efa2c151cb7f4f0c1b63ddd6ab76dd789':
        raise ValueError('checkpoint changed')
    family=json.loads((ROOT/'torch_family_validation.json').read_text())
    if not family.get('passed') or not family.get('unchanged'):raise ValueError('source family audit did not pass')
    for name,entry in family['start_files'].items():
        if entry.get('sha256')!=sha(Path(name)):raise ValueError('audited source changed '+name)
    tools={str(p):sha(p) for p in [V2/'rewrite_tiled.py',V2/'rewrite_attention.py',TOOLS/'build_pair_bank.py',ROOT/'compile_guarded.py']}
    tools_file=ROOT/'graph_tool_identity.json'
    if tools_file.exists():
        if json.loads(tools_file.read_text())!=tools:raise ValueError('graph tool identity changed; require explicit review')
    else:tools_file.write_text(json.dumps(tools,indent=2))
    for a,b in PAIRS:
        d=ROOT/('pair_%d_%d'%(a,b));d.mkdir(exist_ok=True)
        source_paths={str(k):str(compact_source(k)) for k in [a,b]}
        mapping=d/'sources.json';mapping.write_text(json.dumps(source_paths,indent=2))
        policies=ROOT/'pair_policies.json'
        if policies.exists() and json.loads(policies.read_text()).get(d.name)=='private_attention':
            for k in [a,b]:
                proof=ROOT/'buckets'/str(k)/'board_validation.json'
                if not proof.exists() or not json.loads(proof.read_text()).get('passed'):
                    raise RuntimeError('private pair needs validated standalone bucket '+str(k))
            out=ROOT/'private_builds'/d.name;out.parent.mkdir(exist_ok=True)
            if not (out/'models.json').exists():wait_for_host_memory('private_'+d.name)
            build_state=out/'private_pair_build.json'
            if build_state.exists():
                compiler_sha=json.loads(build_state.read_text())['identity']['compiler_sha256']
                if compiler_sha==sha(ROOT/'compile_guarded.py'):compiler_args=['--compiler',ROOT/'compile_guarded.py']
                elif compiler_sha==sha(TOOLS/'compile_shared.py'):compiler_args=[]
                else:raise ValueError('unknown private build compiler identity '+d.name)
            else:compiler_args=['--compiler',ROOT/'compile_guarded.py']
            run('private_'+d.name,[PY,ROOT/'build_private_pair.py','--frames',a,b,'--sources-json',mapping,'--out-dir',out,*compiler_args],reuse_marker=False)
            info=json.loads((out/'models.json').read_text());info['build_dir']=str(out)
            tmp=d/'models.tmp';tmp.write_text(json.dumps(info,indent=2));tmp.replace(d/'models.json')
            save(last_pair=[a,b]);print('PRIVATE_PAIR_COMPILED',a,b,flush=True);continue
        prepare_label='prepare_pair_%d_%d_'%(a,b)+'_'.join(sha(Path(source_paths[str(k)]))[:10] for k in [a,b])
        if not (d/'compact_bank.prepare.json').exists():
            run(prepare_label,[PY,TOOLS/'build_pair_bank.py','--sources-json',mapping,'--buckets',a,b,'--out-dir',d])
        prepare=json.loads((d/'compact_bank.prepare.json').read_text())
        for k in [a,b]:
            entry=prepare[str(k)];source=Path(source_paths[str(k)]).resolve();graph=d/('compact_bank%d.onnx'%k)
            if Path(entry['source']).resolve()!=source or entry['source_sha256']!=sha(source) or entry['onnx_sha256']!=sha(graph):
                raise ValueError('pair preparation provenance mismatch '+d.name+' bucket '+str(k))
        for k in [a,b]:bucket_models(k,d/('compact_bank%d.onnx'%k))
        donor=d/'compact_bank_donor.rknn'
        old_pair_info=d/'models.json'
        if donor.exists() and old_pair_info.exists():
            metadata=json.loads(old_pair_info.read_text())
            if metadata.get('donor_sha256')!=sha(donor):raise ValueError('existing donor metadata mismatch '+d.name)
        reuse=V3/'compact_bank_donor.rknn' if (a,b)==(512,768) else EXT/'pair_704_960/compact_bank_donor.rknn' if (a,b)==(704,960) else None
        if reuse and reusable_compile(reuse,reuse.with_suffix('.onnx'),False) and sha(reuse.with_suffix('.onnx'))==sha(d/'compact_bank_donor.onnx'):
            link(reuse,donor)
            (d/'donor_reused.json').write_text(json.dumps(dict(source=str(reuse),sha256=sha(donor))))
        else:compile_model(d/'compact_bank_donor.onnx',donor)
        (d/'models.json').write_text(json.dumps(dict(pair=[a,b],donor=str(donor),donor_sha256=sha(donor),status='compiled_pending_board_validation'),indent=2))
        save(last_pair=[a,b]);print('PAIR_COMPILED',a,b,flush=True)
    save(status='compiled_all_pending_validation',stage='finished',finished=time.time())


if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save(status='failed',error=repr(exc));raise
