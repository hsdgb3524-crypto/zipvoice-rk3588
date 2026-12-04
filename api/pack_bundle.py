#!/usr/bin/env python3
"""Assemble or verify a relocatable ZipVoice API release from the active board bundle."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil


MANIFESTS = ('config/manifest.dynamic.punctuation.json', 'config/manifest.dynamic.fixed10.json')
CLI = ('dynamic/bin/run_agent', 'dynamic/bin/run_tts',
       'dynamic/bin/zipvoice_agent', 'dynamic/bin/zipvoice_tts')
OVERLAY_FILES = ('README.md', 'api/server.py', 'api/pack_bundle.py', 'api/zipvoice-api.service',
                 'bin/run_api', 'bin/install_api_service')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for piece in iter(lambda: source.read(4 * 1024 * 1024), b''):
            digest.update(piece)
    return digest.hexdigest()


def artifacts(item):
    if isinstance(item, dict):
        if 'path' in item and 'sha256' in item:
            yield item
        for value in item.values():
            yield from artifacts(value)
    elif isinstance(item, list):
        for value in item:
            yield from artifacts(value)


def within(root, path):
    target = path.resolve(strict=True)
    target.relative_to(root)
    return target


def verify(root):
    receipt = json.loads((root / 'release.json').read_text(encoding='utf-8'))
    verified = {}
    for name, expected in receipt['files'].items():
        target = within(root, root / name)
        info = target.stat()
        key = (info.st_dev, info.st_ino)
        if key not in verified:
            verified[key] = sha(target)
        if info.st_size != expected['bytes'] or verified[key] != expected['sha256']:
            raise ValueError(f'Asset verification failed: {name}')
    for name in MANIFESTS:
        manifest = root / name
        for entry in artifacts(json.loads(manifest.read_text(encoding='utf-8'))):
            if Path(entry['path']).is_absolute():
                raise ValueError(f'Absolute manifest asset: {entry["path"]}')
            target = within(root, manifest.parent / entry['path']).relative_to(root).as_posix()
            if receipt['files'][target]['sha256'] != entry['sha256']:
                raise ValueError(f'Manifest verification failed: {target}')
    return receipt


def pack(source, target):
    overlay = Path(__file__).resolve().parent.parent
    plan = {name: source / name for name in (*MANIFESTS, *CLI)}
    for name in ('lib', 'dynamic/lib', 'include', 'licenses'):
        for asset in (source / name).rglob('*'):
            if asset.is_file():
                plan[asset.relative_to(source).as_posix()] = asset
    expected = {}
    for name in MANIFESTS:
        document = source / name
        for entry in artifacts(json.loads(document.read_text(encoding='utf-8'))):
            path = Path(entry['path'])
            if path.is_absolute():
                raise ValueError(f'Expected relative manifest asset: {path}')
            asset = within(source, document.parent / path)
            relative = Path(os.path.normpath(document.parent / path)).relative_to(source).as_posix()
            if expected.setdefault(relative, entry['sha256']) != entry['sha256']:
                raise ValueError(f'Conflicting manifest checksums: {relative}')
            plan[relative] = asset
    plan.update({name: overlay / name for name in OVERLAY_FILES})
    api_readme = overlay / 'api/README.md'
    if api_readme.is_file():
        plan['README.md'] = api_readme
    target.mkdir(parents=True, exist_ok=False)
    files, hashed = {}, {}
    for name, src in sorted(plan.items()):
        # Overlay files are copied so a rebuild can edit the source safely.
        if name in OVERLAY_FILES:
            raw = src.read_bytes().replace(b'\r\n', b'\n')
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            if name.startswith('bin/'):
                dest.chmod(0o755)
            files[name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            continue
        src = within(source, src)
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dest)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copy2(src, dest)
        info = dest.stat()
        key = (info.st_dev, info.st_ino)
        if key not in hashed:
            hashed[key] = sha(dest)
        digest = hashed[key]
        if name in expected and digest != expected[name]:
            raise ValueError(f'Manifest asset differs from active release: {name}')
        files[name] = dict(bytes=info.st_size, sha256=digest)
    (target / 'release.json').write_text(json.dumps(dict(schema=1, files=files), indent=2)+'\n', encoding='utf-8')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if args.verify and not (args.source or args.output):
        path = args.verify.resolve(strict=True)
        files = verify(path)['files']
    elif args.source and args.output and not args.verify:
        path = args.output.resolve()
        files = pack(args.source.resolve(strict=True), path)
    else:
        parser.error('use --verify DIRECTORY or --source DIRECTORY --output DIRECTORY')
    print(json.dumps(dict(directory=str(path), files=len(files), bytes=sum(f['bytes'] for f in files.values()))))


if __name__ == '__main__':
    main()
