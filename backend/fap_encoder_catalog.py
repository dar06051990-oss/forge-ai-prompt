"""Resolve a selected local encoder without relying on a stale UI inventory."""
from __future__ import annotations
from pathlib import Path, PureWindowsPath, PurePosixPath
import os


def clean_root(value):
    if not isinstance(value,(str,os.PathLike)):
        raise ValueError(f"Invalid text encoder folder: {value!r}")
    value=str(value).strip().strip('"').strip("'")
    if not value:
        raise ValueError("Text encoder folder is empty.")
    path=Path(value).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Text encoder folder not found: {path}")
    return path


def relative_name(value):
    if not isinstance(value,str) or not value.strip():
        raise ValueError("Select a text encoder from the model list.")
    # UI lists use forward slashes; Windows can return backslashes.
    # Do NOT accept absolute/drive-qualified paths or traversal, including
    # Windows path syntax on non-Windows test hosts.
    value=value.strip().replace("\\","/")
    windows=PureWindowsPath(value)
    posix=PurePosixPath(value)
    if windows.drive or windows.root or posix.is_absolute() or ".." in posix.parts or not posix.parts:
        raise ValueError(f"Invalid relative encoder path: {value!r}")
    if any(":" in p or "\x00" in p for p in posix.parts):
        raise ValueError(f"Invalid relative encoder path: {value!r}")
    if posix.suffix.lower()!=".safetensors":
        raise ValueError(f"Unsupported encoder file: {value!r} (expected .safetensors)")
    return posix.as_posix()


def resolve_encoder(folder, selection):
    root=clean_root(folder)
    name=relative_name(selection)
    target=root.joinpath(*PurePosixPath(name).parts)
    # Do not resolve the model's own symlink: a local shared model store is
    # valid and the worker checks the lexical path under the configured root.
    if not target.is_file():
        raise FileNotFoundError(
            f"Selected encoder does not exist: {target}. "
            "Refresh the model list and select the file again."
        )
    return root,name,target


def scan(folder, limit=2000):
    root=clean_root(folder)
    entries=[]
    # Enumerate ordinary folders and directory junctions/symlinks. Detect
    # cycles per branch (not globally: aliases can be valid user paths).
    def visit(directory,ancestors):
        if len(entries)>=limit: return
        try:
            resolved=directory.resolve()
            if resolved in ancestors: return
            next_ancestors=ancestors|{resolved}
            children=sorted(directory.iterdir(),key=lambda x:x.name.casefold())
        except (OSError,RuntimeError):
            return
        for p in children:
            if len(entries)>=limit: return
            try:
                if p.is_file() and p.suffix.lower()==".safetensors":
                    entries.append(p.relative_to(root).as_posix())
                elif p.is_dir():
                    visit(p,next_ancestors)
            except (OSError,RuntimeError,ValueError):
                continue
    visit(root,set())
    return sorted(entries,key=str.casefold)


def retain_selection(choices,current):
    try:
        normalized=relative_name(current)
    except ValueError:
        return None
    if normalized in choices:
        return normalized
    # Windows paths are case-insensitive; preserve the actual listed spelling.
    if os.name=="nt":
        matches=[name for name in choices if name.casefold()==normalized.casefold()]
        if len(matches)==1:
            return matches[0]
    return None
