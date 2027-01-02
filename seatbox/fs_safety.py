"""Symlink- and hard-link-safe atomic file persistence helpers."""
from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from pathlib import Path

_SUPPRESSED_FSYNC_ERRNOS = frozenset({
    errno.EINVAL,
    errno.ENOTSUP,
    getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
    errno.EROFS,
})


def _raise_if_symlink_dir(part: str, cur: Path, dir_fd: int, exc: OSError) -> None:
    if exc.errno == errno.ELOOP:
        raise ValueError(f"Refusing to write inside symlink directory: {cur}") from exc
    if exc.errno == errno.ENOTDIR:
        try:
            st = os.lstat(part, dir_fd=dir_fd)
            if stat.S_ISLNK(st.st_mode):
                raise ValueError(f"Refusing to write inside symlink directory: {cur}") from exc
        except OSError:
            pass
    raise exc


def _open_parent_dir_fd(parent: Path, *, reject_symlink: bool) -> int:
    """Walk ancestor directories from anchor using dir_fd + O_NOFOLLOW to defeat symlink/TOCTOU swaps."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    open_flags = dir_flags | (nofollow if reject_symlink else 0)

    raw_path = Path(os.fspath(parent))
    if not raw_path.is_absolute():
        raw_path = Path(os.getcwd()) / raw_path
    anchor = raw_path.anchor or os.sep
    parts = raw_path.parts[1:] if raw_path.is_absolute() else raw_path.parts

    cur = Path(anchor)
    dir_fd = os.open(anchor, dir_flags)
    try:
        for part in parts:
            if not part or part == ".":
                continue
            if part == "..":
                # Walk parent literally via dir_fd so `sym_dir/../real` still rejects `sym_dir`.
                cur = cur / part
                try:
                    next_fd = os.open("..", open_flags, dir_fd=dir_fd)
                except OSError as exc:
                    if reject_symlink:
                        _raise_if_symlink_dir("..", cur, dir_fd, exc)
                    raise
                os.close(dir_fd)
                dir_fd = next_fd
                continue
            cur = cur / part
            try:
                next_fd = os.open(part, open_flags, dir_fd=dir_fd)
            except FileNotFoundError:
                try:
                    os.mkdir(part, 0o700, dir_fd=dir_fd)
                except FileExistsError:
                    pass
                try:
                    next_fd = os.open(part, open_flags, dir_fd=dir_fd)
                except OSError as exc:
                    if reject_symlink:
                        _raise_if_symlink_dir(part, cur, dir_fd, exc)
                    raise
            except OSError as exc:
                if reject_symlink:
                    _raise_if_symlink_dir(part, cur, dir_fd, exc)
                raise
            os.close(dir_fd)
            dir_fd = next_fd
        return dir_fd
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(dir_fd)
        raise


def _check_existing_target(
    name: str,
    display_path: Path,
    *,
    dir_fd: int | None = None,
    reject_symlink: bool,
    max_target_links: int | None,
) -> None:
    try:
        st = os.lstat(name, dir_fd=dir_fd) if dir_fd is not None else os.lstat(display_path)
    except FileNotFoundError:
        return
    except OSError as exc:
        if exc.errno == errno.ENOTDIR:
            raise
        raise
    if reject_symlink and stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing to overwrite symlink target: {display_path}")
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(f"Refusing to overwrite directory target: {display_path}")
    if max_target_links is not None and stat.S_ISREG(st.st_mode) and st.st_nlink > max_target_links:
        raise ValueError(f"Refusing to overwrite hard-linked target ({st.st_nlink} links): {display_path}")


def _fsync_dir_fd(dir_fd: int) -> None:
    try:
        os.fsync(dir_fd)
    except OSError as exc:
        if exc.errno not in _SUPPRESSED_FSYNC_ERRNOS:
            raise


def _fsync_parent_dir(parent: Path) -> None:
    dir_fd = -1
    try:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        dir_fd = os.open(str(parent), flags)
        _fsync_dir_fd(dir_fd)
    except OSError as exc:
        if exc.errno not in _SUPPRESSED_FSYNC_ERRNOS:
            raise
    finally:
        if dir_fd >= 0:
            with contextlib.suppress(OSError):
                os.close(dir_fd)


def atomic_write_bytes(
    path: str | Path,
    payload: bytes,
    *,
    mode: int = 0o600,
    reject_symlink: bool = True,
    max_target_links: int | None = 1,
) -> Path:
    """Atomically write bytes with strict permissions applied before any data is written.

    Walks all ancestor directories with ``O_DIRECTORY | O_NOFOLLOW`` when ``reject_symlink=True``,
    creates an unpredictable temporary file inside the pinned ``dir_fd``, applies ``fchmod(fd, mode)``
    before writing, calls ``fsync``, verifies the target is neither a symlink nor hard-linked
    beyond ``max_target_links``, and replaces atomically via ``os.replace(..., src_dir_fd, dst_dir_fd)``.
    """
    target = Path(path)
    name = target.name
    if not name or name in (".", ".."):
        raise ValueError(f"Refusing to write invalid target path: {target}")

    dir_fd = _open_parent_dir_fd(target.parent, reject_symlink=reject_symlink)
    tmp_name = ""
    fd = -1
    closed = False
    try:
        _check_existing_target(
            name,
            target,
            dir_fd=dir_fd,
            reject_symlink=reject_symlink,
            max_target_links=max_target_links,
        )

        create_flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        for _ in range(16):
            candidate = f".{name}.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(candidate, create_flags, mode, dir_fd=dir_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if fd < 0 or not tmp_name:
            raise OSError(errno.EEXIST, f"Could not create unique temporary file for {target}")

        os.fchmod(fd, mode)
        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write while writing temporary file")
            written += n
        os.fsync(fd)
        os.close(fd)
        closed = True

        # Re-check target immediately prior to replace inside the same pinned dir_fd.
        _check_existing_target(
            name,
            target,
            dir_fd=dir_fd,
            reject_symlink=reject_symlink,
            max_target_links=max_target_links,
        )
        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = ""
        _fsync_dir_fd(dir_fd)
        return target
    except BaseException:
        if fd >= 0 and not closed:
            with contextlib.suppress(OSError):
                os.close(fd)
        if tmp_name:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
        raise
    finally:
        with contextlib.suppress(OSError):
            os.close(dir_fd)


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    mode: int = 0o600,
    reject_symlink: bool = True,
    max_target_links: int | None = 1,
) -> Path:
    """Atomically write UTF-8 text using :func:`atomic_write_bytes`."""
    return atomic_write_bytes(
        path,
        text.encode(encoding),
        mode=mode,
        reject_symlink=reject_symlink,
        max_target_links=max_target_links,
    )
