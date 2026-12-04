#!/usr/bin/env python3
"""Create a strict SDK manifest from Antigravity's validated bucket registry.

Run on the RK3588. No inference, model compilation, or model file mutation.
Voice files must already be mono/24k/2..5s and paired with a transcript.
"""
import argparse
import hashlib
import json
from pathlib import Path


def asset(path):
    path = Path(path).resolve(strict=True)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return {'path': str(path), 'sha256': h.hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', required=True)
    p.add_argument('--model-package', required=True)
    p.add_argument('--vocoder', required=True)
    p.add_argument('--voices', required=True, help='JSON array: id, audio path, transcript, pair_verified')
    p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=3, choices=[1, 2, 3])
    p.add_argument('--mode', default='punctuation', choices=['punctuation', 'fixed10'])
    p.add_argument('--allow-unreviewed-voice', action='store_true', help='Development evaluation only')
    args = p.parse_args()
    r = json.loads(Path(args.registry).read_text())
    models = []
    for b in r['buckets']:
        v = b['validation']
        if (b['validation_status'] != 'ready' or not v['shape_check']['passed']
                or not v['numerical_check']['passed'] or not v['dup_context_multicore']['passed']):
            raise ValueError('Unverified bucket: %s' % b['bucket_size'])
        a = asset(b['paths']['board'])
        if a['sha256'] != b['file_metrics']['sha256']:
            raise ValueError('Registry artifact mismatch: ' + a['path'])
        a.update(frames=b['bucket_size'], validated=True)
        models.append(a)
    voices = []
    for v in json.loads(Path(args.voices).read_text(encoding='utf-8')):
        voices.append(dict(id=v['id'], audio=asset(v['audio']), transcript=v['transcript'],
                           pair_verified=bool(v.get('pair_verified', False))))
    if not voices:
        raise ValueError('At least one voice required')
    pkg = Path(args.model_package)
    manifest = dict(schema_version=1, encoder=asset(pkg/'encoder.int8.onnx'),
                    tokens=asset(pkg/'tokens.txt'), lexicon=asset(pkg/'lexicon.txt'),
                    vocoder=asset(args.vocoder), models=models, voices=voices,
                    default_voice=voices[0]['id'], default_mode=args.mode, steps=4,
                    decoder_workers=args.workers, cpu_workers=2, cpu_threads=2,
                    max_inflight=6, fade_edges=True, compress_silence=True,
                    allow_unreviewed_voice=args.allow_unreviewed_voice)
    Path(args.output).write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('Manifest written; %d stock entries, runtime selects 1 or 2.' % len(models))


if __name__ == '__main__':
    main()
