#!/usr/bin/env python3
"""Board-only inventory/rollback test. Tone fixtures are not voice-quality tests."""
import bisect
import ctypes
import fcntl
import hashlib
import json
import math
import struct
import sys
import traceback
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'sdk' / 'tools'))
from benchmark_sdk import SDK, snapshot, normalize

ROOT = Path('/path/to/board-tts/research_20261109/bucket_expansion_full')
OUT = ROOT / 'sdk_inventory_validation'
RELEASE = ROOT / 'release/manifest.inventory.punctuation.dev.json'
PROXY = ROOT / 'sdk/build-board/librknn_shared_fault_proxy.so'
LIBRARY = ROOT / 'sdk/build-board/libzipvoice_rknn.so'
TEXT = '测试参考音频测试参考音频测试参考音频测试。测试参考音频。'
SHORT = '测试参考音频。'


def available_kib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1])
    raise RuntimeError('MemAvailable unavailable')


def select(stock, p, mode):
    chosen = []
    for g in ([250] if mode == 'fixed10' else [250, 500]):
        index = bisect.bisect_left(stock, p + g)
        if index == len(stock):
            raise ValueError('no stock bucket fits P=%d' % p)
        b = stock[index]
        if b not in chosen:
            chosen.append(b)
    return chosen


def intervals(stock):
    groups = []
    for p in range(188, 470):
        pair = select(stock, p, 'punctuation')
        if groups and groups[-1]['pair'] == pair:
            groups[-1]['p_max'] = p
        else:
            groups.append({'pair': pair, 'p_min': p, 'p_max': p})
    for row in groups:
        row['p'] = (row['p_min'] + row['p_max']) // 2
    return groups


def absolute_artifact_paths(node, base):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == 'path' and isinstance(value, str):
                p = Path(value)
                node[key] = str((base / p).resolve() if not p.is_absolute() else p)
            else:
                absolute_artifact_paths(value, base)
    elif isinstance(node, list):
        for value in node:
            absolute_artifact_paths(value, base)


def make_voice(p):
    count = (p - 1) * 256
    path = OUT / ('tone_p%d.wav' % p)
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        samples = (int(1800 * math.sin(2 * math.pi * 220 * i / 24000) +
                       1100 * math.sin(2 * math.pi * 337 * i / 24000))
                   for i in range(count))
        wav.writeframes(b''.join(struct.pack('<h', x) for x in samples))
    phrase = '测试参考音频'
    chars = round(count / 24000 * 4.5)
    transcript = (phrase * ((chars + len(phrase) - 1) // len(phrase)))[:chars]
    return {'id': 'fixture_p%d' % p, 'audio': {'path': str(path),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()},
            'transcript': transcript, 'pair_verified': False}


def main():
    # Preserve a result even if setup or validation fails, and never touch release.
    OUT.mkdir(parents=True, exist_ok=True)
    result = {'passed': False, 'fixture_note': 'Synthetic tones test interfaces only; no voice quality or cloning claim.',
              'stages': [], 'final_contexts': None, 'final_memories': None}
    sdk = None
    proxy = None
    lock = None
    failure = None

    def save():
        (OUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    def record(stage, **values):
        result['stages'].append(dict(stage=stage, **values))
        save()

    def counts():
        return {'contexts': proxy.zv_test_live_contexts(), 'memories': proxy.zv_test_live_memories(),
                'failures': proxy.zv_test_failures(), 'fds': len(list(Path('/proc/self/fd').iterdir())),
                'memory': snapshot()}

    def expect_info(info, p, buckets, donor, contexts, memories):
        observed = counts()
        record('configured', info=info, observed=observed, expected_p=p, expected_buckets=buckets)
        assert info['ready'] and info['prompt_frames'] == p, info
        assert info['resident_buckets'] == buckets, info
        assert info['weight_donor_loaded'] == donor, info
        bank_id = 'pair_%d_%d' % tuple(buckets) if donor else None
        assert info['active_bank_id'] == bank_id, info
        assert observed['contexts'] == contexts and observed['memories'] == memories, observed

    def run_checked(label, text):
        # Writing WAV makes benchmark_sdk's callback explicitly check all PCM for finiteness.
        run = sdk.run(text, OUT / (label + '.wav'))
        record('run', label=label, result=run, observed=counts())
        assert run['status'] == 0, run
        callbacks = run['callbacks']
        assert callbacks and [e['index'] for e in callbacks] == list(range(len(callbacks))), callbacks
        assert ''.join(e['text'] for e in callbacks) == normalize(text), callbacks
        assert sum(e['samples'] for e in callbacks) > 0 and run['audio_s'] > 0, run

    try:
        if not __debug__:
            raise RuntimeError('run without Python -O: validation uses assertions')
        lock = (ROOT / '.npu_test.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX)
        result['mem_available_kib'] = available_kib()
        save()
        assert result['mem_available_kib'] > 5 * 1024 * 1024, 'MemAvailable must exceed 5 GiB'
        manifest = json.loads(RELEASE.read_text(encoding='utf-8'))
        absolute_artifact_paths(manifest, RELEASE.parent)
        manifest['rknn_library'] = str(PROXY)
        manifest['allow_unreviewed_voice'] = True
        assert manifest.get('decoder_workers', 3) == 3, 'resource-count expectations require three decoder workers'
        assert manifest.get('reuse_internal_workspace') is True
        assert manifest.get('share_bucket_weights') is True
        stock = sorted(m['frames'] for m in manifest['models'])
        assert stock == list(range(448, 1025, 64)), stock
        assert all(not m.get('shared_from_donor', False) for m in manifest['models'])
        rows = intervals(stock)
        assert len(rows) == 11 and all(len(row['pair']) == 2 for row in rows), rows
        expected_ids = {'pair_%d_%d' % tuple(row['pair']) for row in rows}
        banks = manifest['weight_donors']
        assert len(banks) == 11 and {b['id'] for b in banks} == expected_ids
        for bank in banks:
            expected = [int(x) for x in bank['id'].split('_')[1:]]
            assert sorted(m['frames'] for m in bank['models']) == expected, bank['id']
            for consumer in bank['models']:
                if consumer['frames'] == 896:
                    target = Path(consumer['path']).resolve(strict=True)
                    alias_dir = OUT / bank['id'] / 'build_896'
                    alias_dir.mkdir(parents=True, exist_ok=True)
                    link = alias_dir / 'consumer.rknn'
                    if link.is_symlink():
                        assert link.resolve() == target, (link, target)
                    elif link.exists():
                        raise RuntimeError('fixture alias already exists and is not a symlink: %s' % link)
                    else:
                        link.symlink_to(target)
                    consumer['path'] = str(link)  # Preserve alias for proxy injection, not resolved target.
        fixture_ids = set()
        for row in rows:
            voice = make_voice(row['p'])
            fixture_ids.add(voice['id'])
            manifest['voices'].append(voice)
        assert len({v['id'] for v in manifest['voices']}) == len(manifest['voices'])
        default_voice = manifest['default_voice']
        assert default_voice not in fixture_ids
        manifest['default_mode'] = 'punctuation'
        fixture_manifest = OUT / 'manifest.json'
        fixture_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        result['intervals'] = rows
        result['default_voice'] = default_voice
        record('fixture_ready', manifest=str(fixture_manifest))
        proxy = ctypes.CDLL(str(PROXY))
        proxy.zv_test_fail_next_bucket.argtypes = [ctypes.c_int]
        proxy.zv_test_fail_next_bucket.restype = None
        for name in ('zv_test_live_contexts', 'zv_test_live_memories', 'zv_test_failures'):
            getattr(proxy, name).restype = ctypes.c_int
        sdk = SDK(LIBRARY, fixture_manifest)
        record('initial', info=sdk.info(), observed=counts())
        assert sdk.info()['voice_id'] == default_voice
        for row in rows:
            p, pair = row['p'], row['pair']
            voice = 'fixture_p%d' % p
            rc = sdk.configure(voice, 'punctuation')
            record('configure_attempt', voice=voice, mode='punctuation', rc=rc, error=sdk.error())
            assert rc == 0, sdk.error()
            expect_info(sdk.info(), p, pair, True, 7, 9)
            for repeat in range(3):
                run_checked('p%d_punctuation_%d' % (p, repeat + 1), TEXT)
            rc = sdk.configure(voice, 'fixed10')
            record('configure_attempt', voice=voice, mode='fixed10', rc=rc, error=sdk.error())
            assert rc == 0, sdk.error()
            expect_info(sdk.info(), p, select(stock, p, 'fixed10'), False, 3, 6)
            run_checked('p%d_fixed10' % p, SHORT)
        rc = sdk.configure(default_voice, 'punctuation')
        record('restore_default_attempt', rc=rc, error=sdk.error())
        assert rc == 0, sdk.error()
        before_info = sdk.info()
        before_counts = counts()
        record('rollback_before', info=before_info, observed=before_counts)
        assert before_info['ready'] and before_info['weight_donor_loaded']
        assert before_counts['contexts'] == 7 and before_counts['memories'] == 9
        target = next(row for row in rows if row['pair'] == [640, 896])
        prior_failures = proxy.zv_test_failures()
        proxy.zv_test_fail_next_bucket(896)
        rc = sdk.configure('fixture_p%d' % target['p'], 'punctuation')
        error = sdk.error()  # Capture before making any further SDK call.
        after_info, after_counts = sdk.info(), counts()
        record('rollback_after', rc=rc, error=error, info=after_info, observed=after_counts)
        assert rc != 0 and error and after_counts['failures'] == prior_failures + 1
        assert after_info['ready'] and after_info['voice_id'] == before_info['voice_id']
        assert after_info['mode'] == before_info['mode']
        assert after_info['resident_buckets'] == before_info['resident_buckets']
        assert after_info['weight_donor_loaded'] and after_info['active_bank_id'] == before_info['active_bank_id']
        assert after_counts['contexts'] == 7 and after_counts['memories'] == 9
        run_checked('rollback_default', SHORT)
    except BaseException as exc:
        failure = exc
        result['error'] = '%s: %s' % (type(exc).__name__, exc)
        result['traceback'] = traceback.format_exc()
        save()
    finally:
        if sdk is not None:
            try:
                sdk.destroy()
            except BaseException as exc:
                result['destroy_error'] = '%s: %s' % (type(exc).__name__, exc)
                failure = failure or exc
        if proxy is not None:
            result['final_contexts'] = proxy.zv_test_live_contexts()
            result['final_memories'] = proxy.zv_test_live_memories()
            result['final_failures'] = proxy.zv_test_failures()
            if result['final_contexts'] or result['final_memories']:
                failure = failure or RuntimeError('resources remain after destroy')
                result['cleanup_error'] = 'resources remain after destroy'
        result['after'] = snapshot()
        result['passed'] = failure is None
        save()
        if lock is not None:
            lock.close()
    if failure is not None:
        raise failure
    print('INVENTORY_VALIDATION', OUT / 'result.json', flush=True)


if __name__ == '__main__':
    main()
