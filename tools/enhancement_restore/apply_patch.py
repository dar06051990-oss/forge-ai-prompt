"""Restore the original enhancement to the verified Forge AI Prompt source."""
from pathlib import Path
import hashlib
import os
import sys
import tempfile
import urllib.request

REF = 'a1f3eea51e919d56cf09bc0f6898b1e7a29daf5e'
URL = f'https://raw.githubusercontent.com/dar06051990-oss/forge-ai-prompt/{REF}/'
SCRIPT = 'scripts/forge_ai_prompt.py'
BACKEND = 'backend/fap_generation_enhancer.py'
BASE_BLOB = '8a0f26920211b991b959154c4fa8d6912ca04205'
TARGETS = {SCRIPT: '027275627ad7e77199fd85d9fab4467fe7a7da00',
           BACKEND: '6ab326f590181e4ef7d4c343698f3f03d928ea0e'}


def blob_id(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode('ascii') + raw).hexdigest()


def canonical(raw):
    return raw.removeprefix(b'\xef\xbb\xbf').replace(b'\r\n', b'\n')


def fetch(rel):
    print(f'Downloading {rel} ...', flush=True)
    with urllib.request.urlopen(URL + rel, timeout=60) as response:
        raw = response.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or blob_id(raw) != TARGETS[rel]:
        raise ValueError(f'Git blob checksum mismatch: {rel}. No files changed.')
    compile(raw, rel, 'exec')
    return raw


def atomic_write(path, data):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.fap_restore_', delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def install(root, downloader=fetch):
    root = Path(root).resolve()
    if not (root / SCRIPT).is_file() or not (root / 'backend/fap_worker_client.py').is_file():
        raise ValueError('Select the forge-ai-prompt extension folder, not the Forge root.')
    originals = {}
    for rel in TARGETS:
        path = root / rel
        if path.is_symlink():
            raise ValueError(f'Symbolic link at {rel}; refusing to replace it.')
        originals[rel] = path.read_bytes() if path.exists() else None
    local_id = blob_id(canonical(originals[SCRIPT]))
    if local_id not in (BASE_BLOB, TARGETS[SCRIPT]):
        raise ValueError('The local forge_ai_prompt.py differs from the verified base. No files changed. Send that file for a targeted merge.')
    if all(raw is not None and blob_id(canonical(raw)) == TARGETS[rel] for rel, raw in originals.items()):
        print('All five enhancement modes are already installed. No files changed.')
        return None
    # Download and verify everything before modifying the installation.
    incoming = {rel: downloader(rel) for rel in TARGETS}
    for rel, raw in incoming.items():
        if blob_id(raw) != TARGETS[rel]:
            raise ValueError(f'Git blob checksum mismatch: {rel}. No files changed.')
        compile(raw, rel, 'exec')
    for rel, raw in originals.items():
        path = root / rel
        if (path.read_bytes() if path.exists() else None) != raw:
            raise RuntimeError(f'{rel} changed during download. Close Forge and retry.')
    applied = []
    try:
        for rel in (BACKEND, SCRIPT):
            path = root / rel
            applied.append(rel)
            atomic_write(path, incoming[rel])
            if blob_id(path.read_bytes()) != TARGETS[rel]:
                raise RuntimeError(f'Post-write verification failed: {rel}')
    except Exception:
        for rel in reversed(applied):
            try:
                if originals[rel] is None:
                    (root / rel).unlink(missing_ok=True)
                else:
                    atomic_write(root / rel, originals[rel])
            except Exception as exc:
                print(f'Automatic rollback failed for {rel}: {exc}', file=sys.stderr)
        raise
    print('Installed: Soft, Strong, Adaptive, Advanced, Attention.')
    print('User presets, settings, private runtime and dependencies were not changed.')
    print('No backup files created.')
    print('Restart Forge completely. Enhancement is OFF by default.')
    return True


if __name__ == '__main__':
    try:
        if len(sys.argv) != 2:
            raise ValueError('Specify the extension folder.')
        install(sys.argv[1])
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
