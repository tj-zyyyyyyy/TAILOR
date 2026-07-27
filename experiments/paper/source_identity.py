"""Current-tree identity for code that can affect the clean Group-C results."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess


def _relevant(relative: str) -> bool:
    path = PurePosixPath(relative)
    parts = path.parts
    return (
        bool(parts)
        and (
            parts[0] == 'experiments'
            or parts[:2] == ('third_party', 'xtrapolation')
            or (len(parts) == 1 and path.name.startswith('requirements'))
        )
    )


def relevant_source_tree(repo_root: Path) -> dict[str, object]:
    """Hash tracked plus nonignored untracked relevant files using POSIX path names.

    The commit itself is useful provenance but cannot be a publication-time freshness check:
    committing generated results necessarily advances ``HEAD``. This content identity remains
    stable across a result-only commit and changes for modifications, additions, or deletions in
    ``experiments/``, ``third_party/xtrapolation/``, or root ``requirements*`` files.
    """
    root = Path(repo_root).resolve()
    result = subprocess.run(
        ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
        cwd=root,
        check=True,
        capture_output=True,
    )
    names = result.stdout.decode('utf-8', errors='surrogateescape').split('\0')
    paths = sorted({name for name in names if name and _relevant(name)})
    digest = hashlib.sha256(b'groupc-relevant-source-v1\0')
    for relative in paths:
        posix = PurePosixPath(relative).as_posix()
        if posix.startswith('../') or posix.startswith('/'):
            raise RuntimeError(f'unsafe Git path in relevant source identity: {relative!r}')
        path = root.joinpath(*PurePosixPath(posix).parts)
        if path.is_symlink():
            kind = b'symlink'
            payload = os.readlink(path).encode('utf-8', errors='surrogateescape')
        elif path.is_file():
            kind = b'file'
            payload = path.read_bytes()
        else:
            # A tracked deletion remains in ``git ls-files --cached`` and must invalidate the hash.
            kind = b'missing'
            payload = b''
        digest.update(posix.encode('utf-8', errors='surrogateescape'))
        digest.update(b'\0')
        digest.update(kind)
        digest.update(b'\0')
        digest.update(hashlib.sha256(payload).digest())
    return {
        'schema': 1,
        'sha256': digest.hexdigest(),
        'file_count': len(paths),
    }
