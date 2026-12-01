"""Restore the pinned offline dependency attachment into this source checkout."""
import argparse
import errno
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def expected_path(root, name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or p.parts[0] != 'dependencies':
        raise RuntimeError('Unsafe dependency path: ' + name)
    target = root.joinpath(*p.parts)
    parent = target
    while parent != root:
        if parent.is_symlink():
            raise RuntimeError('Refusing symbolic-link dependency path: ' + str(parent))
        parent = parent.parent
    if not target.resolve().is_relative_to(root):
        raise RuntimeError('Dependency path escapes checkout')
    return target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, help='ZIP downloaded from this repository Release')
    p.add_argument('--check', action='store_true', help='Check already restored dependencies only')
    a = p.parse_args()
    root = ROOT.resolve()
    manifest = json.loads((root / 'offline_assets.json').read_text(encoding='utf-8'))
    entries = {item['path']: item for item in manifest['files']}
    if a.check:
        for name, item in entries.items():
            target = expected_path(root, name)
            if not target.is_file() or target.stat().st_size != item['bytes'] or file_sha(target) != item['sha256']:
                raise RuntimeError('Missing or changed offline dependency: ' + name)
        print(json.dumps(dict(status='OFFLINE_DEPENDENCIES_VERIFIED', files=len(entries))))
        return 0
    archive = (a.archive or root / manifest['archive'].get('path', 'environment/' + manifest['archive']['name'])).resolve()
    if not archive.is_file():
        raise FileNotFoundError('Download the Release attachment and pass --archive: ' + manifest['archive']['name'])
    if archive.stat().st_size != manifest['archive']['bytes'] or file_sha(archive) != manifest['archive']['sha256']:
        raise RuntimeError('Offline attachment checksum differs; download the complete pinned attachment')
    for name, item in entries.items():
        target = expected_path(root, name)
        if target.exists() and (not target.is_file() or target.stat().st_size != item['bytes'] or file_sha(target) != item['sha256']):
            raise RuntimeError('Existing different file preserved; use a clean checkout: ' + str(target))
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or set(names) != set(entries):
            raise RuntimeError('Unexpected offline attachment member set')
        for name, item in entries.items():
            info = z.getinfo(name)
            if info.file_size != item['bytes'] or stat.S_ISLNK(info.external_attr >> 16):
                raise RuntimeError('Unexpected dependency member: ' + name)
            target = expected_path(root, name)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(prefix='.restore_', suffix='.tmp', dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    with z.open(name) as source:
                        shutil.copyfileobj(source, stream, 1024 * 1024)
                except BaseException:
                    stream.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                if temporary.stat().st_size != item['bytes'] or file_sha(temporary) != item['sha256']:
                    raise RuntimeError('Dependency extraction checksum differs: ' + name)
                try:
                    temporary.replace(target)
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
                    with temporary.open('rb') as source, target.open('xb') as dest:
                        shutil.copyfileobj(source, dest, 1024 * 1024)
                    if target.stat().st_size != item['bytes'] or file_sha(target) != item['sha256']:
                        raise RuntimeError('Direct-write dependency checksum differs: ' + name)
            finally:
                temporary.unlink(missing_ok=True)
    print(json.dumps(dict(status='OFFLINE_DEPENDENCIES_RESTORED', files=len(entries),
                          archive_sha256=manifest['archive']['sha256'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
