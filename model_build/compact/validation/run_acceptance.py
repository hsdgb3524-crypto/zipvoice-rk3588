"""Host-side final acceptance; waits for every per-graph and bank gate."""
import json
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import time

ROOT = Path(__file__).resolve().parent
BOARD = '/path/to/board-tts/research_20261109/bucket_expansion_full'
BOARD_HOST = os.environ.get('ZIPVOICE_BOARD_HOST', 'board-host')
OPTS = ['-o', 'HostName=' + BOARD_HOST, '-o', 'ConnectTimeout=8',
        '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=6']
SSH = ['ssh', *OPTS, 'opi']
RSH = shlex.join(['ssh', *OPTS])
STATE = dict(status='waiting', pid=os.getpid(), completed=[])


def save(**kw):
    STATE.update(kw)
    p = ROOT / 'acceptance_progress.tmp'
    p.write_text(json.dumps(STATE, ensure_ascii=False, indent=2))
    p.replace(ROOT / 'acceptance_progress.json')


def board(label, args, timeout=3600):
    save(status='running', stage=label)
    with (ROOT / 'logs' / (label + '.log')).open('w') as f:
        subprocess.run(SSH + [shlex.join(args)], stdout=f, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)
    STATE['completed'].append(label)
    save()


def fetch(src, dst):
    subprocess.run(['rsync', '-aq', '-e', RSH, 'opi:' + src, str(dst)], check=True)


def verify_frozen_inputs():
    family = json.loads((ROOT / 'torch_family_validation.json').read_text())
    records = {path: row['sha256'] for path, row in family['start_files'].items()}
    records.update(json.loads((ROOT / 'graph_tool_identity.json').read_text()))
    for path, expected in records.items():
        digest = hashlib.sha256()
        with Path(path).open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError('frozen audited input changed: ' + path)


def finish_acceptance():
    board('real_voice_audio_comparison', ['python3', BOARD + '/compare_sdk_audio.py',
          '--independent', BOARD + '/acceptance_bench/demo_3p335_independent',
          '--shared', BOARD + '/acceptance_bench/demo_3p335_shared',
          '--out', BOARD + '/real_voice_audio_comparison.json'])
    fetch(BOARD + '/real_voice_audio_comparison.json', ROOT / 'real_voice_audio_comparison.json')
    comparison = json.loads((ROOT / 'real_voice_audio_comparison.json').read_text())
    if not comparison['passed']:
        raise RuntimeError('same-core real-voice audio comparison failed')
    library = BOARD + '/sdk/build-board/libzipvoice_rknn.so'
    board('sdk_api_regression', ['taskset', '-c', '4-7', 'python3',
          BOARD + '/sdk/tools/benchmark_sdk.py', '--lib', library,
          '--manifest', BOARD + '/release/manifest.inventory.punctuation.dev.json',
          '--text-file', '/path/to/board-tts/research_20261107/zipvoice_sdk/board_results/long.txt',
          '--out-dir', BOARD + '/api_regression', '--runs', '1', '--checks'])
    fetch(BOARD + '/api_regression/checks.json', ROOT / 'sdk_api_checks.json')
    checks = json.loads((ROOT / 'sdk_api_checks.json').read_text())
    if not all(row['passed'] for row in checks.values()):
        raise RuntimeError('C API regression failed')
    verify_frozen_inputs()
    save(status='passed', stage='finished', finished=time.time())


def main():
    save(stage='waiting_for_all_model_gates')
    while True:
        state = json.loads((ROOT / 'validation_progress.json').read_text())
        if state['status'] == 'failed':
            raise RuntimeError('model gate failed: ' + state.get('error', 'unknown'))
        if state['status'] == 'all_models_validated_sdk_acceptance_pending':
            break
        time.sleep(15)
    source = json.loads((ROOT / 'torch_family_validation.json').read_text())
    if not source['passed'] or not source['unchanged']:
        raise RuntimeError('independent source-family audit did not pass')
    verify_frozen_inputs()
    for name in ['validate_sdk_inventory.py', 'benchmark_memory.py', 'validate_manifest_files.py',
                 'compare_sdk_audio.py']:
        subprocess.run(['rsync', '-aq', '-e', RSH, str(ROOT / name), 'opi:' + BOARD + '/'], check=True)
    board('all_manifest_file_hashes', ['python3', BOARD + '/validate_manifest_files.py',
          '--manifest', BOARD + '/release/manifest.inventory.fixed10.dev.json',
          '--manifest', BOARD + '/release/manifest.inventory.punctuation.dev.json'])
    fetch(BOARD + '/manifest_files_validation.json', ROOT / 'manifest_files_validation.json')
    proxy = BOARD + '/sdk/build-board/librknn_shared_fault_proxy.so'
    library = BOARD + '/sdk/build-board/libzipvoice_rknn.so'
    board('build_inventory_fault_proxy', ['g++', '-O2', '-std=c++17', '-fPIC', '-shared',
          BOARD + '/sdk/tests/rknn_shared_fault_proxy.cpp', '-ldl', '-o', proxy])
    board('sdk_inventory_validation', ['taskset', '-c', '4-7', 'python3', BOARD + '/validate_sdk_inventory.py'])
    fetch(BOARD + '/sdk_inventory_validation/result.json', ROOT / 'sdk_inventory_validation.json')
    result = json.loads((ROOT / 'sdk_inventory_validation.json').read_text())
    if not result['passed']:
        raise RuntimeError('inventory SDK acceptance did not pass')
    for mode, expected in [('fixed10', 'dfccc5c4f42bb2bac6fe021c56c957eb3c6836655b32e368fd3dd3beaa7f4227'),
                           ('punctuation', '637ad64b20e0acfb72e4445a8542cb747eb84dcb7fc287b6e1500694d8bcf862')]:
        manifest = BOARD + '/release/manifest.inventory.%s.dev.json' % mode
        out = BOARD + '/acceptance_bench/' + mode
        board('sdk_bench_' + mode, ['taskset', '-c', '4-7', 'python3', BOARD + '/benchmark_memory.py',
              '--manifest', manifest, '--library', library, '--out', out, '--rounds', '3'])
        dest = ROOT / 'acceptance_bench' / mode
        dest.mkdir(parents=True, exist_ok=True)
        fetch(out + '/result.json', dest / 'result.json')
        proof = json.loads((dest / 'result.json').read_text())
        if not proof['passed'] or proof['wav_sha256'] != [expected] * 3:
            raise RuntimeError('default %s output regressed' % mode)
    # A real, existing 3.335 s voice exercises the mixed-layout partial-share bank.
    # Both controls use the same finalized compact standalone math, not old graphs.
    base = json.loads((ROOT / 'release/manifest.inventory.punctuation.dev.json').read_text())
    base['default_voice'] = 'demo_3p335'
    for shared in [False, True]:
        label = 'demo_3p335_' + ('shared' if shared else 'independent')
        config = dict(base, share_bucket_weights=shared)
        config_path = ROOT / 'release' / ('manifest.' + label + '.json')
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
        subprocess.run(['rsync', '-aq', '-e', RSH, str(config_path), 'opi:' + BOARD + '/release/'], check=True)
        out = BOARD + '/acceptance_bench/' + label
        board('sdk_bench_' + label, ['taskset', '-c', '4-7', 'python3', BOARD + '/benchmark_memory.py',
              '--manifest', BOARD + '/release/' + config_path.name, '--library', library,
              '--out', out, '--rounds', '3'])
        dest = ROOT / 'acceptance_bench' / label
        dest.mkdir(parents=True, exist_ok=True)
        fetch(out + '/result.json', dest / 'result.json')
        proof = json.loads((dest / 'result.json').read_text())
        if not proof['passed'] or proof['info']['resident_buckets'] != [576, 832]:
            raise RuntimeError('3.335 s real-voice benchmark did not use expected pair')
    finish_acceptance()


if __name__ == '__main__':
    try:
        main()
    except BaseException as e:
        save(status='failed', error=repr(e))
        raise
