#!/usr/bin/env python3
"""Compare shared PCM with standalone PCM on the same segment and NPU core.

Round ordering and core assignment may differ. No numerical tolerance is used.
Only observed segment/core combinations are covered; both sides must cover the
same complete set, and repeated observations must themselves be byte-identical.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import wave

KEY_FIELDS = ('index', 'bucket', 'core', 'frames', 'text')
CONDITIONS = ('voice_id', 'mode', 'steps', 'decoder_workers', 'cpu_workers',
              'cpu_threads', 'speed', 'seed', 'prompt_frames', 'reference_s',
              'resident_buckets')
INFO_FIELDS = ('voice_id', 'mode', 'steps', 'prompt_frames', 'reference_s',
               'resident_buckets', 'decoder_workers', 'cpu_workers')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def describe(key):
    return dict(zip(KEY_FIELDS, key))


def read_benchmark(directory, shared):
    directory = Path(directory)
    report = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    require(report.get('passed') is True, 'benchmark did not pass: ' + str(directory))
    library = report.get('library_sha256', '')
    require(isinstance(library, str) and re.fullmatch('[0-9a-f]{64}', library),
            'missing/invalid library SHA256')
    manifest = report['manifest']
    require(manifest.get('share_bucket_weights') is shared,
            'incorrect sharing control: ' + str(directory))
    control_manifest = dict(manifest)
    control_manifest.pop('share_bucket_weights')
    info = report['info']
    require(info.get('ready') is True, 'SDK is not ready')
    require(info.get('share_bucket_weights') is shared, 'SDK sharing flag disagrees')
    require(info.get('weight_donor_loaded') is shared, 'SDK donor control disagrees')
    info_conditions = {key: info[key] for key in INFO_FIELDS}
    info_environment = {key: info[key] for key in
                        ('sample_rate', 'ort_version', 'ort_api', 'rknn_version',
                         'stock_buckets', 'max_inflight', 'reuse_internal_workspace')
                        if key in info}
    runs = report['runs']
    require(isinstance(runs, list) and runs, 'no benchmark rounds')
    groups, rounds = {}, []
    common_conditions = None
    common_layout = None
    common_text = None
    for number, run in enumerate(runs):
        require(run.get('status') == 0, 'failed synthesis round')
        metrics = run['native_metrics']
        require(metrics.get('cancelled') is False, 'cancelled synthesis round')
        conditions = {key: metrics[key] for key in CONDITIONS}
        require(conditions['steps'] == 4, 'expected four flow steps')
        require(all(conditions[key] == value for key, value in info_conditions.items()),
                'round conditions disagree with SDK info')
        if common_conditions is None:
            common_conditions = conditions
        require(conditions == common_conditions, 'conditions changed between rounds')
        segments = metrics['segments']
        require(isinstance(segments, list) and segments, 'no PCM segments')
        require([s['index'] for s in segments] == list(range(len(segments))),
                'segment indices are not in callback order')
        layout = [(s['index'], s['bucket'], s['frames'], s['text']) for s in segments]
        text = ''.join(s['text'] for s in segments)
        if common_layout is None:
            common_layout, common_text = layout, text
        require(layout == common_layout and text == common_text,
                'text or segment planning changed between rounds')
        callbacks = run['callbacks']
        require(len(callbacks) == len(segments), 'callback/segment count differs')
        for segment, callback in zip(segments, callbacks):
            require(all(callback[key] == segment[key] for key in ('index', 'text', 'samples'))
                    and callback['sample_rate'] == 24000,
                    'callback metadata disagrees with native segment')
        path = directory / ('run_%d.wav' % number)
        wav_bytes = path.read_bytes()
        with wave.open(str(path), 'rb') as wav:
            require((wav.getnchannels(), wav.getsampwidth(), wav.getframerate(),
                     wav.getcomptype()) == (1, 2, 24000, 'NONE'),
                    'expected 24 kHz mono PCM16 WAV: ' + str(path))
            samples = wav.getnframes()
            pcm = wav.readframes(samples)
            require(len(pcm) == samples * 2, 'truncated WAV PCM')
        require(all(type(s['samples']) is int and s['samples'] > 0 for s in segments),
                'invalid segment sample count')
        require(sum(s['samples'] for s in segments) == samples == metrics['samples'],
                'segment sample counts do not cover the WAV exactly')
        offset = 0
        signature = []
        for segment in segments:
            key = tuple(segment[field] for field in KEY_FIELDS)
            require(type(segment['core']) is int
                    and 0 <= segment['core'] < conditions['decoder_workers'],
                    'invalid segment core')
            end = offset + segment['samples'] * 2
            block = pcm[offset:end]
            offset = end
            if key in groups:
                require(groups[key]['pcm'] == block,
                        'same-core repeated PCM differs: ' + str(describe(key)))
            else:
                groups[key] = {'pcm': block, 'observations': []}
            groups[key]['observations'].append(number)
            signature.append(describe(key))
        require(offset == len(pcm), 'unaccounted WAV bytes')
        rounds.append({'round': number, 'wav_sha256': sha(wav_bytes),
                       'pcm_sha256': sha(pcm), 'samples': samples,
                       'signature': signature})
    if 'wav_sha256' in report:
        require(report['wav_sha256'] == [row['wav_sha256'] for row in rounds],
                'recorded WAV hashes disagree with round files')
    return {'manifest': control_manifest, 'library_sha256': library,
            'conditions': common_conditions, 'info_conditions': info_conditions,
            'info_environment': info_environment,
            'layout': common_layout, 'text': common_text,
            'groups': groups, 'rounds': rounds}


def compare(independent, shared):
    proof = {'passed': False, 'groupcount': 0, 'roundhashes': {},
             'core_sensitive_segments': [],
             'criterion': 'Byte-identical PCM16 for every observed segment/core key; '
                          'identical key coverage in both modes; no error tolerance.'}
    try:
        a = read_benchmark(independent, False)
        b = read_benchmark(shared, True)
        proof['roundhashes'] = {name: rows['rounds'] for name, rows in
                                (('independent', a), ('shared', b))}
        for field in ('manifest', 'library_sha256', 'conditions', 'info_conditions',
                      'info_environment', 'layout', 'text'):
            require(a[field] == b[field], 'comparison control differs: ' + field)
        ka, kb = set(a['groups']), set(b['groups'])
        proof['missing_in_shared'] = [describe(key) for key in sorted(ka - kb)]
        proof['missing_in_independent'] = [describe(key) for key in sorted(kb - ka)]
        require(ka == kb, 'observed segment/core key coverage differs')
        proof['groups'] = []
        for key in sorted(ka):
            ga, gb = a['groups'][key], b['groups'][key]
            require(ga['pcm'] == gb['pcm'], 'shared PCM differs: ' + str(describe(key)))
            proof['groups'].append(dict(describe(key), pcm_sha256=sha(ga['pcm']),
                                        samples=len(ga['pcm']) // 2,
                                        independent_rounds=ga['observations'],
                                        shared_rounds=gb['observations']))
        by_segment = {}
        for key, group in a['groups'].items():
            base = (key[0], key[1], key[3], key[4])
            by_segment.setdefault(base, []).append((key[2], group))
        for base, variants in sorted(by_segment.items()):
            if len({group['pcm'] for core, group in variants}) > 1:
                proof['core_sensitive_segments'].append({
                    'index': base[0], 'bucket': base[1], 'frames': base[2], 'text': base[3],
                    'cores': [{'core': core, 'pcm_sha256': sha(group['pcm']),
                               'samples': len(group['pcm']) // 2}
                              for core, group in sorted(variants)]})
        proof.update(passed=True, groupcount=len(ka), conditions=a['conditions'],
                     library_sha256=a['library_sha256'], text=a['text'])
    except Exception as exc:
        proof['error'] = '%s: %s' % (type(exc).__name__, exc)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--independent', required=True, type=Path)
    parser.add_argument('--shared', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    proof = compare(args.independent, args.shared)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'passed': proof['passed'], 'groupcount': proof['groupcount'],
                      'core_sensitive_segments': len(proof['core_sensitive_segments']),
                      'error': proof.get('error')}, ensure_ascii=False))
    return 0 if proof['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
