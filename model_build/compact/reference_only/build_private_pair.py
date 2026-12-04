#!/usr/bin/env python3
"""Build one experimental private-attention pair; no deployment or board validation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT.parent / 'bucket_extension_handoff'
PATTERN = '(self_attn|nonlin_attention)'
EXPECTED = '193.6796875'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, nargs=2, required=True, metavar=('A', 'B'))
    parser.add_argument('--sources-json', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--compiler', type=Path)
    args = parser.parse_args()
    frames = sorted(args.frames)
    if frames[0] <= 0 or frames[0] == frames[1]:
        parser.error('frames must be two distinct positive integers')
    source_file = args.sources_json.resolve(strict=True)
    source_map = json.loads(source_file.read_text(encoding='utf-8'))
    sources = {}
    for b in frames:
        p = Path(source_map[str(b)])
        p = (p if p.is_absolute() else source_file.parent / p).resolve(strict=True)
        sources[str(b)] = {'path': str(p), 'sha256': digest(p)}
    builder = (TOOLS / 'build_pair_bank.py').resolve(strict=True)
    compiler = (args.compiler or (TOOLS / 'compile_shared.py')).resolve(strict=True)
    identity = {'frames': frames, 'sources_json': str(source_file), 'sources': sources,
                'private_node_pattern': PATTERN, 'expected_shared_fp16_mib': EXPECTED,
                'builder_sha256': digest(builder), 'compiler_sha256': digest(compiler),
                'python': str(Path(sys.executable).resolve())}
    out = args.out_dir.resolve()
    if out == ROOT or out in ROOT.parents or any(p == out or p in out.parents for p in (ROOT / 'buckets', ROOT / 'release', ROOT / 'sdk')):
        raise ValueError('out-dir must be an independent pair directory')
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / 'private_pair_build.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state.get('identity') != identity:
            raise ValueError('existing output has different source or configuration')
    else:
        if any(out.iterdir()):
            raise ValueError('refusing untracked nonempty output directory')
        state = {'identity': identity, 'stages': {}, 'status': 'building'}
        atomic_json(state_path, state)

    def validate_report(report, command, output):
        cfg = dict(target_platform='rk3588', optimization_level=3, single_core_mode=True,
                   enable_flash_attention=False, remove_reshape=False,
                   compress_weight=False, model_pruning=False)
        if '--slave' in command: cfg['remove_weight'] = True
        if not report.get('passed') or report.get('config') != cfg or report.get('do_quantization') is not False:
            raise RuntimeError('compile report configuration mismatch')
        source = Path(command[2]).resolve()
        if Path(report['source']).resolve() != source:
            raise RuntimeError('compile report source mismatch')
        if 'source_sha256' in report and report['source_sha256'] != digest(source):
            raise RuntimeError('compile report source SHA mismatch')
        if 'model_sha256' in report and report['model_sha256'] != digest(output):
            raise RuntimeError('compile report model SHA mismatch')

    def stage(name, command, outputs, build_report=None):
        for entry in sources.values():
            if digest(Path(entry['path'])) != entry['sha256']:
                raise RuntimeError('source changed during build: ' + entry['path'])
        old = state['stages'].get(name)
        if old and old.get('passed'):
            for path in outputs:
                if not path.is_file() or digest(path) != old['outputs'].get(str(path)):
                    raise RuntimeError('existing output missing or changed: %s' % path)
            if build_report:
                report = json.loads(build_report.read_text(encoding='utf-8'))
                if not report.get('passed') or digest(build_report) != old['build_report_sha256']:
                    raise RuntimeError('existing build report invalid: %s' % build_report)
                validate_report(report, command, outputs[0])
            return
        def safe_to_retry(row):
            if not build_report or row.get('rc') in (None, 0):
                return False
            if row.get('command') != [str(x) for x in command]:
                return False
            if any(p.exists() for p in outputs) or build_report.exists():
                return False
            log = Path(row.get('log', ''))
            if not log.is_file():
                return False
            text = log.read_text(encoding='utf-8', errors='replace')
            return ('less than 6 GiB free' in text or 'less than 5.5 GiB free (bounded compiler)' in text)
        history = []
        if old:
            if not safe_to_retry(old):
                raise RuntimeError('previous failed or incomplete stage %s; use a new output directory' % name)
            history = old.get('attempts', []) + [{k: v for k, v in old.items() if k != 'attempts'}]
        elif any(p.exists() for p in outputs) or (build_report and build_report.exists()):
            raise RuntimeError('untracked existing stage artifact for %s' % name)
        while True:
            log = out / (name + ('.log' if not history else '.attempt_%d.log' % (len(history) + 1)))
            if log.exists():
                raise RuntimeError('untracked existing log %s' % log)
            row = {'command': [str(x) for x in command], 'log': str(log), 'passed': False,
                   'rc': None, 'seconds': None, 'attempts': history}
            state['stages'][name] = row
            atomic_json(state_path, state)
            started = time.monotonic()
            try:
                with log.open('x', encoding='utf-8') as stream:
                    proc = subprocess.run([str(x) for x in command], stdout=stream, stderr=subprocess.STDOUT,
                                          check=False)
                row['rc'] = proc.returncode
                row['seconds'] = time.monotonic() - started
                if proc.returncode != 0:
                    if safe_to_retry(row):
                        history = history + [{k: v for k, v in row.items() if k != 'attempts'}]
                        atomic_json(state_path, state)
                        time.sleep(20)
                        continue
                    raise RuntimeError('%s failed with rc %d; see %s' % (name, proc.returncode, log))
                if not all(p.is_file() for p in outputs):
                    raise RuntimeError('%s did not produce all expected artifacts' % name)
                if build_report:
                    report = json.loads(build_report.read_text(encoding='utf-8'))
                    if not report.get('passed'):
                        raise RuntimeError('%s compile build report did not pass' % name)
                    validate_report(report, command, outputs[0])
                    row['build_report_sha256'] = digest(build_report)
                row['outputs'] = {str(p): digest(p) for p in outputs}
                row['passed'] = True
                return
            finally:
                if row['seconds'] is None:
                    row['seconds'] = time.monotonic() - started
                atomic_json(state_path, state)

    graphs = [out / ('compact_bank%d.onnx' % b) for b in frames]
    donor_graph = out / 'compact_bank_donor.onnx'
    prepare = out / 'compact_bank.prepare.json'
    stage('prepare', [sys.executable, builder, '--sources-json', source_file, '--buckets',
                      *frames, '--out-dir', out, '--private-node-pattern', PATTERN,
                      '--expected-shared-fp16-mib', EXPECTED], [*graphs, donor_graph, prepare])
    models = []
    for b, graph in zip(frames, graphs):
        model = out / ('consumer_%d.rknn' % b)
        stage('compile_consumer_%d' % b, [sys.executable, compiler, graph, model, '--slave'],
              [model], model.with_suffix('.build.json'))
        models.append(model)
    donor = out / 'compact_bank_donor.rknn'
    stage('compile_donor', [sys.executable, compiler, donor_graph, donor],
          [donor], donor.with_suffix('.build.json'))
    result = {'pair': frames, 'donor': str(donor), 'donor_sha256': digest(donor),
              'status': 'compiled_pending_board_validation',
              'consumer_overrides': {str(b): {'path': str(model), 'sha256': digest(model)}
                                     for b, model in zip(frames, models)}}
    models_path = out / 'models.json'
    if models_path.exists():
        if json.loads(models_path.read_text(encoding='utf-8')) != result:
            raise RuntimeError('existing models.json differs from verified outputs')
    else:
        atomic_json(models_path, result)
    state['status'] = 'compiled_pending_board_validation'
    atomic_json(state_path, state)
    print('PRIVATE_PAIR_COMPILED', models_path, flush=True)


if __name__ == '__main__':
    main()
