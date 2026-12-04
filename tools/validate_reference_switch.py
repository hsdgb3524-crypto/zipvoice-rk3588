#!/usr/bin/env python3
"""Hardware regression for existing paired voice fixtures; never cuts audio."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from benchmark_sdk import SDK, OK, INVALID, snapshot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lib', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--text-file', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--voices', nargs='+', required=True)
    p.add_argument('--reject-voices', nargs='*', default=[])
    p.add_argument('--fault-library')
    p.add_argument('--rollback-from')
    p.add_argument('--rollback-to')
    p.add_argument('--fail-bucket', type=int)
    a = p.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    text = Path(a.text_file).read_text(encoding='utf-8')
    result = dict(library_sha256=hashlib.sha256(Path(a.lib).read_bytes()).hexdigest(),
                  config_checks={}, variants=[])
    def save():
        (out/'reference_variants.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    s = SDK(a.lib, a.manifest)
    try:
        for voice in a.reject_voices:
            before = s.info(); status = s.configure(voice, 'punctuation')
            assert status == INVALID and before == s.info(), (voice, status, s.error())
            result['config_checks'][voice] = dict(passed=True, error=s.error())
            save(); print('CONFIG_REJECTED', voice, flush=True)
        for voice in a.voices:
            assert s.configure(voice, 'punctuation') == OK, s.error()
            info = s.info(); assert len(info['resident_buckets']) <= 2
            run = s.run(text, out/(voice+'.wav'))
            assert run['status'] == OK, run['error']
            result['variants'].append(dict(voice=voice, info=info, run=run))
            save(); print('VARIANT', voice, 'P', info['prompt_frames'], 'BUCKETS', info['resident_buckets'], 'RTF', run['host_rtf'], 'TTFT', run['host_ttft_ms'], flush=True)
    finally:
        s.destroy()
    if a.fault_library:
        assert a.rollback_from and a.rollback_to and a.fail_bucket
        manifest = json.loads(Path(a.manifest).read_text())
        manifest['rknn_library'] = str(Path(a.fault_library).resolve())
        mf = out/'manifest.fault.dev.json'
        mf.write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
        proxy = ct.CDLL(a.fault_library)
        proxy.zv_test_fail_next_bucket.argtypes = [ct.c_int]
        for n in ['zv_test_live_contexts', 'zv_test_peak_contexts', 'zv_test_failures']:
            getattr(proxy, n).restype = ct.c_int
        s = SDK(a.lib, str(mf))
        try:
            assert s.configure(a.rollback_from, 'punctuation') == OK, s.error()
            before = s.info(); contexts = proxy.zv_test_live_contexts()
            proxy.zv_test_fail_next_bucket(a.fail_bucket)
            status = s.configure(a.rollback_to, 'punctuation'); error = s.error()
            assert status != OK and before == s.info(), (status, error)
            assert proxy.zv_test_failures() == 1
            assert proxy.zv_test_live_contexts() == contexts
            assert proxy.zv_test_peak_contexts() <= 2*before['decoder_workers']
            run = s.run('系统已经准备好了。')
            assert run['status'] == OK and run['callbacks']
            assert s.configure(a.rollback_to, 'punctuation') == OK, s.error()
            assert len(s.info()['resident_buckets']) <= 2
            result['config_checks']['second_new_pool_failure'] = dict(
                passed=True, injected_error=error, old_state_usable=True,
                contexts_after_rollback=contexts, peak_contexts=proxy.zv_test_peak_contexts(),
                memory_after=snapshot(), info_after_recovery=s.info())
        finally:
            s.destroy()
        assert proxy.zv_test_live_contexts() == 0
        result['config_checks']['all_contexts_released'] = dict(passed=True, live_contexts=0)
        save(); print('ROLLBACK_AND_RELEASE_PASSED', flush=True)
    print('REFERENCE_REGRESSION_PASSED', flush=True)


if __name__ == '__main__':
    main()
