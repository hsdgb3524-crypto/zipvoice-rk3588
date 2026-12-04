#!/usr/bin/env python3
"""Exercise the native synchronous API and record end-to-end host timings.

Requires Linux /proc for memory snapshots. No model runtimes are imported in Python.
"""
import argparse
import array
import ctypes as ct
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import unicodedata
import wave
import numpy as np

OK, INVALID, BUSY, CANCELLED = 0, 1, 4, 5
CALLBACK = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_float), ct.c_size_t, ct.c_int,
                        ct.c_size_t, ct.c_char_p, ct.c_void_p)


def now():
    return time.perf_counter()


def snapshot():
    result = {"rss_kb": None, "pss_kb": None}
    try:
        with open('/proc/self/smaps_rollup', encoding='ascii') as f:
            for line in f:
                if line.startswith('Rss:'):
                    result['rss_kb'] = int(line.split()[1])
                elif line.startswith('Pss:'):
                    result['pss_kb'] = int(line.split()[1])
    except OSError:
        pass
    return result


def normalize(text):
    # Mirrors the SDK's numeric/punctuation pass and NFC; kept separate so that
    # callback concatenation can be checked against the actual input.
    digits = '零一二三四五六七八九'
    def number(n):
        if n < 10: return digits[n]
        if n < 20: return '十' + (digits[n % 10] if n % 10 else '')
        if n < 100: return digits[n // 10] + '十' + (digits[n % 10] if n % 10 else '')
        unit = 1000 if n >= 1000 else 100
        r = n % unit
        return digits[n // unit] + ('千' if unit == 1000 else '百') + (('零' if r < unit // 10 else '') + number(r) if r else '')
    punct = {'，': ',', '、': ',', '：': ',', ':': ',', '；': ';',
             '。': '.', '？': '?', '！': '!', '…': '...'}
    out, i = [], 0
    is_digit = lambda c: '0' <= c <= '9'
    while i < len(text):
        if is_digit(text[i]):
            b = i
            while i < len(text) and is_digit(text[i]): i += 1
            e = i
            decimal = i + 1 < len(text) and text[i] == '.' and is_digit(text[i + 1])
            frac = i
            if decimal:
                i += 1
                frac = i
                while i < len(text) and is_digit(text[i]): i += 1
            if e - b > 4 or (not decimal and e - b == 4 and i < len(text) and text[i] == '年'):
                out.append(''.join(digits[int(c)] for c in text[b:e]))
            else:
                out.append(number(int(text[b:e])))
            if decimal: out.append('点' + ''.join(digits[int(c)] for c in text[frac:i]))
        else:
            out.append(punct.get(text[i], text[i]))
            i += 1
    return unicodedata.normalize('NFC', ''.join(out))


class SDK:
    def __init__(self, lib, manifest):
        self.lib = ct.CDLL(str(Path(lib).resolve()))
        L = self.lib
        L.zv_create.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_size_t]; L.zv_create.restype = ct.c_void_p
        L.zv_configure.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p]; L.zv_configure.restype = ct.c_int
        L.zv_synthesize.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_float, ct.c_uint64, CALLBACK, ct.c_void_p, ct.c_void_p, ct.c_size_t]; L.zv_synthesize.restype = ct.c_int
        for name in ('zv_get_metrics', 'zv_last_error', 'zv_get_info'):
            fn = getattr(L, name); fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]; fn.restype = ct.c_size_t
        L.zv_cancel.argtypes = [ct.c_void_p]; L.zv_cancel.restype = None
        L.zv_destroy.argtypes = [ct.c_void_p]; L.zv_destroy.restype = ct.c_int
        error = ct.create_string_buffer(8192)
        start = now(); self.handle = L.zv_create(os.fsencode(str(Path(manifest).resolve())), error, len(error)); self.create_s = now() - start
        if not self.handle: raise RuntimeError('create: ' + error.value.decode('utf-8', 'replace'))
        self.destroyed = False

    def get(self, name):
        fn = getattr(self.lib, name)
        n = fn(self.handle, None, 0)
        if not n: raise RuntimeError(name + ' failed')
        b = ct.create_string_buffer(n)
        if fn(self.handle, b, n) > n: raise RuntimeError(name + ' changed while reading')
        return b.value.decode('utf-8')

    def info(self): return json.loads(self.get('zv_get_info'))
    def error(self): return self.get('zv_last_error')
    def configure(self, voice, mode): return self.lib.zv_configure(self.handle, voice.encode(), mode.encode())
    def destroy(self):
        if self.destroyed: raise RuntimeError('destroy called twice')
        self.destroyed = True
        status = self.lib.zv_destroy(self.handle)
        if status != OK: raise RuntimeError('destroy status %d' % status)
        self.handle = None

    def run(self, text, out_path=None, speed=1.0, seed=666, action=None):
        events, errors = [], []
        writer = None
        started = now()
        first = [None]
        samples, sample_rate = [0], [None]
        if out_path is not None:
            writer = wave.open(str(out_path), 'wb'); writer.setnchannels(1); writer.setsampwidth(2); writer.setframerate(24000)
        @CALLBACK
        def callback(pcm, count, rate, index, segment, user):
            try:
                t = now()
                if first[0] is None: first[0] = t
                decoded = segment.decode('utf-8')
                if sample_rate[0] is not None and sample_rate[0] != rate: raise ValueError('sample rate changed')
                if rate != 24000: raise ValueError('unexpected sample rate %s' % rate)
                sample_rate[0] = rate
                samples[0] += count
                events.append({'index': index, 'text': decoded, 'samples': count, 'sample_rate': rate, 'host_callback_s': t - started})
                if writer:
                    vals = np.ctypeslib.as_array(pcm, shape=(count,))
                    if not np.isfinite(vals).all(): raise ValueError('non-finite PCM')
                    vals = np.clip(vals, -1.0, 1.0)
                    writer.writeframesraw(np.rint(vals * np.where(vals < 0, 32768, 32767)).astype('<i2').tobytes())
                return 1 if action is None or action(self, events) else 0
            except BaseException as exc:
                errors.append(exc)
                return 0
        before = snapshot()
        # API wall includes callbacks, native metrics retrieval, JSON parse and a
        # deterministic JSON serialization. WAV header finalization is excluded.
        start_api = now(); started = start_api
        try:
            status = self.lib.zv_synthesize(self.handle, text.encode('utf-8'), speed, seed, callback, None, None, 0)
            metrics_text = self.get('zv_get_metrics')
            metrics = json.loads(metrics_text) if metrics_text else None
            json.dumps(metrics, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
            wall = now() - start_api
        finally:
            if writer: writer.close()
        after = snapshot()
        if errors: raise RuntimeError('Python callback failed') from errors[0]
        audio_s = samples[0] / sample_rate[0] if sample_rate[0] else 0.0
        return {'status': status, 'error': self.error() if status not in (OK, CANCELLED) else '',
                'native_metrics': metrics, 'host_api_wall_s': wall,
                'host_rtf': wall / audio_s if audio_s else None,
                'host_ttft_ms': (first[0] - start_api) * 1000 if first[0] is not None else None,
                'audio_s': audio_s, 'memory_before': before, 'memory_after': after, 'callbacks': events}


def ensure(test, message):
    if not test: raise AssertionError(message)


def checks(sdk, text, baseline, out_dir):
    results = {}
    def check(name, fn):
        try:
            detail = fn(); results[name] = {'passed': True, 'detail': detail}
        except Exception as exc:
            results[name] = {'passed': False, 'error': '%s: %s' % (type(exc).__name__, exc)}
        (out_dir / 'checks.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    def invalid_checks():
        out = {}
        for name, val, speed in [('unknown_emoji', baseline['callbacks'][0]['text'] + '。🫠', 1.0), ('speed_zero', text, 0.0)]:
            r = sdk.run(val, speed=speed)
            ensure(r['status'] == INVALID and not r['callbacks'], name + ' should return INVALID without callbacks: ' + str(r['status']))
            ensure(r['native_metrics'] is None, name + ' retained stale metrics')
            if name == 'unknown_emoji': ensure('unknown' in r['error'].lower(), 'error did not identify unknown text: ' + r['error'])
            out[name] = {'status': r['status'], 'callbacks': 0, 'error': r['error']}
        return out
    def normal_check():
        ensure([e['index'] for e in baseline['callbacks']] == list(range(len(baseline['callbacks']))), 'indices not contiguous')
        ensure(''.join(e['text'] for e in baseline['callbacks']) == normalize(text), 'normalized text mismatch')
        limit = sdk.info()['max_inflight']
        peak = baseline['native_metrics']['peak_inflight']
        ensure(peak <= limit, 'peak in-flight exceeds limit')
        return {'segments': len(baseline['callbacks']), 'peak_inflight': peak, 'max_inflight': limit}
    check('ordered_normal_text_and_inflight', normal_check)
    check('invalid_input_no_output', invalid_checks)
    def config_check():
        before = sdk.info(); status = sdk.configure('__zipvoice_nonexistent_voice__', before['mode']); after = sdk.info()
        ensure(status != OK, 'unknown voice unexpectedly accepted')
        ensure(before == after, 'failed configure changed info')
        short = baseline['callbacks'][0]['text']
        r = sdk.run(short); ensure(r['status'] == OK and r['callbacks'], 'old configuration cannot synthesize')
        return {'status': status, 'old_configuration_usable': True}
    check('failed_configure_is_transactional', config_check)
    def reentry():
        statuses = []
        def action(s, events):
            @CALLBACK
            def nested(*args): return 1
            st = s.lib.zv_synthesize(s.handle, b'x', 1.0, 666, nested, None, None, 0)
            ds = s.lib.zv_destroy(s.handle)
            statuses.append([st, ds]); return False
        r = sdk.run(text, action=action)
        ensure(statuses == [[BUSY, BUSY]], 'reentrant calls did not return BUSY: '+repr(statuses))
        ensure(r['status'] == CANCELLED and r['native_metrics'] and r['native_metrics']['cancelled'], 'cancel result missing')
        ensure(len(r['callbacks']) == 1 and r['audio_s'] > 0, 'missing delivered prefix')
        return {'reentrant_statuses': statuses, 'status': r['status'], 'audio_s': r['audio_s'], 'native_metrics': r['native_metrics']}
    check('callback_reentry_and_cancel', reentry)
    def external_cancel():
        signal = threading.Event(); stop = threading.Event(); times = {}
        def cancel_worker():
            # Repeated signals avoid the race with the engine resetting its flag
            # at entry; cancellation cannot interrupt an in-progress native call.
            while not stop.wait(0.02):
                if not signal.is_set(): times['first_signal'] = now(); signal.set()
                sdk.lib.zv_cancel(sdk.handle)
        worker = threading.Thread(target=cancel_worker); worker.start()
        try:
            r = sdk.run(text, action=lambda s, ev: not signal.is_set())
            times['returned'] = now()
        finally:
            stop.set(); worker.join()
        ensure(signal.is_set(), 'inconclusive: synthesis finished before cancellation signal')
        ensure(not r['callbacks'], 'a callback arrived before cancellation completed')
        ensure(r['status'] == CANCELLED and r['native_metrics'] and r['native_metrics']['cancelled'], 'external cancellation did not return cancellation metrics')
        return {'status': r['status'], 'callbacks': len(r['callbacks']), 'host_api_wall_s': r['host_api_wall_s'], 'cancel_to_return_s': times['returned'] - times['first_signal'], 'native_metrics': r['native_metrics'], 'note': 'No fixed deadline: an in-progress RKNN call is not interruptible.'}
    check('external_cancel_before_callback', external_cancel)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lib', required=True); ap.add_argument('--manifest', required=True)
    ap.add_argument('--text-file', required=True); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--runs', type=int, default=2); ap.add_argument('--mode', choices=['punctuation', 'fixed10'])
    ap.add_argument('--voice'); ap.add_argument('--checks', action='store_true')
    args = ap.parse_args()
    if args.runs < 1: ap.error('--runs must be >= 1')
    text = Path(args.text_file).read_text(encoding='utf-8'); expected = normalize(text)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    sdk = SDK(args.lib, args.manifest)
    results = {'create_s': sdk.create_s, 'input_file': str(Path(args.text_file).resolve()), 'runs': []}
    exit_code = 0
    try:
        info = sdk.info()
        if args.voice or args.mode:
            status = sdk.configure(args.voice or info['voice_id'], args.mode or info['mode'])
            if status != OK: raise RuntimeError('configure: ' + sdk.error())
            info = sdk.info()
        results['info'] = info
        for i in range(args.runs):
            r = sdk.run(text, out / ('run_%02d.wav' % (i + 1)))
            r['temperature'] = 'fresh_after_create' if i == 0 else 'warm_same_engine'
            results['runs'].append(r)
            (out / 'benchmark.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
            ensure(r['status'] == OK, 'run failed: ' + r['error'])
            ensure([v['index'] for v in r['callbacks']] == list(range(len(r['callbacks']))), 'callback indices not contiguous')
            ensure(''.join(v['text'] for v in r['callbacks']) == expected, 'callback text differs from normalized input')
            ensure(r['native_metrics']['peak_inflight'] <= info['max_inflight'], 'inflight limit exceeded')
        if args.checks:
            report = checks(sdk, text, results['runs'][0], out)
            if not all(v['passed'] for v in report.values()): exit_code = 1
    finally:
        sdk.destroy()
    return exit_code


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as e:
        print('benchmark_sdk:', e, file=sys.stderr)
        sys.exit(1)
