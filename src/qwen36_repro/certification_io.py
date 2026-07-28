from __future__ import annotations

import ctypes
from contextlib import contextmanager
from dataclasses import dataclass
import errno
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
import sys
from typing import Callable, Iterator


CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class CertificationIOError(ValueError):
    pass


class ExclusivePublishUnavailable(CertificationIOError):
    pass


class DestinationExists(CertificationIOError):
    pass


def close_descriptor(
    descriptor: int,
    *,
    suppress_errors: bool = False,
) -> bool:
    """Close an owned fd with one path-free, typed failure policy."""
    try:
        os.close(descriptor)
    except OSError as error:
        if suppress_errors:
            return False
        raise CertificationIOError(
            "unable to close certification descriptor"
        ) from error
    return True


def close_descriptors(
    *descriptors: int | None,
    suppress_errors: bool = False,
) -> bool:
    """Close several owned fds while preserving the first typed failure."""
    first_error: CertificationIOError | None = None
    all_closed = True
    for descriptor in descriptors:
        if descriptor is None:
            continue
        try:
            closed = close_descriptor(
                descriptor,
                suppress_errors=suppress_errors,
            )
        except CertificationIOError as error:
            all_closed = False
            first_error = first_error or error
        else:
            all_closed = all_closed and closed
    if first_error is not None:
        raise first_error
    return all_closed


@contextmanager
def managed_descriptor(
    descriptor: int,
) -> Iterator[int]:
    """Close an fd without allowing cleanup to mask a primary error."""
    primary_error = False
    try:
        yield descriptor
    except BaseException:
        primary_error = True
        raise
    finally:
        close_descriptor(
            descriptor,
            suppress_errors=primary_error,
        )


@dataclass(frozen=True)
class FileSnapshot:
    path: Path
    relative: PurePosixPath
    label: str
    data: bytes
    identity: tuple[int, int]
    size: int
    mtime_ns: int
    sha256: str
    max_bytes: int


@dataclass
class OutputTarget:
    path: Path
    relative: PurePosixPath
    parent_relative: PurePosixPath
    name: str
    parent_descriptor: int
    parent_identity: tuple[int, int]
    exists: bool
    is_symlink: bool
    symlink_target_exists: bool

    def close(self, *, suppress_errors: bool = False) -> bool:
        if self.parent_descriptor >= 0:
            descriptor = self.parent_descriptor
            self.parent_descriptor = -1
            return close_descriptor(
                descriptor,
                suppress_errors=suppress_errors,
            )
        return True


def _identity(status: os.stat_result) -> tuple[int, int]:
    return status.st_dev, status.st_ino


class RootedRepository:
    """Component-safe access rooted at one retained repository descriptor."""

    def __init__(self, root: Path) -> None:
        descriptor: int | None = None
        try:
            input_root = Path(os.path.abspath(root))
            resolved = root.resolve(strict=True)
            descriptor = os.open(
                resolved,
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0),
            )
            status = os.fstat(descriptor)
        except (OSError, RuntimeError) as error:
            if descriptor is not None:
                close_descriptor(descriptor, suppress_errors=True)
            raise CertificationIOError(
                "repository root must exist"
            ) from error
        if not stat.S_ISDIR(status.st_mode):
            close_descriptor(descriptor, suppress_errors=True)
            raise CertificationIOError(
                "repository root must be a directory"
            )
        self.root = resolved
        self.input_root = input_root
        self.descriptor = descriptor
        self.identity = _identity(status)

    def close(self, *, suppress_errors: bool = False) -> bool:
        if self.descriptor >= 0:
            descriptor = self.descriptor
            self.descriptor = -1
            return close_descriptor(
                descriptor,
                suppress_errors=suppress_errors,
            )
        return True

    def relative(
        self,
        value: Path | PurePosixPath | str,
        label: str,
    ) -> PurePosixPath:
        raw = os.fspath(value)
        native = Path(raw)
        if ".." in native.parts:
            raise CertificationIOError(
                f"{label} must exist inside repository root"
            )
        if native.is_absolute():
            relative: Path | None = None
            for accepted_root in (self.root, self.input_root):
                try:
                    relative = native.relative_to(accepted_root)
                    break
                except ValueError:
                    continue
            if relative is None:
                raise CertificationIOError(
                    f"{label} must exist inside repository root"
                )
            native = relative
        text = native.as_posix()
        parsed = PurePosixPath(text)
        if (
            not text
            or text in {".", "/"}
            or parsed.is_absolute()
            or ".." in parsed.parts
            or CONTROL_CHAR_RE.search(text)
        ):
            raise CertificationIOError(
                f"{label} must use a safe repository-relative path"
            )
        return parsed

    def _open_directory(
        self,
        relative: PurePosixPath,
        label: str,
    ) -> int:
        current = os.dup(self.descriptor)
        try:
            for component in relative.parts:
                following = os.open(
                    component,
                    os.O_RDONLY
                    | getattr(os, "O_DIRECTORY", 0)
                    | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=current,
                )
                try:
                    close_descriptor(current)
                except CertificationIOError:
                    close_descriptor(
                        following,
                        suppress_errors=True,
                    )
                    raise
                current = following
            status = os.fstat(current)
            if not stat.S_ISDIR(status.st_mode):
                raise CertificationIOError(
                    f"{label} must be a directory"
                )
            return current
        except CertificationIOError:
            close_descriptor(current, suppress_errors=True)
            raise
        except OSError as error:
            close_descriptor(current, suppress_errors=True)
            raise CertificationIOError(
                f"{label} must exist inside repository root"
            ) from error

    def open_directory(
        self,
        value: Path | PurePosixPath | str,
        label: str,
    ) -> tuple[PurePosixPath, int, tuple[int, int]]:
        native = Path(os.fspath(value))
        if (
            os.fspath(value) in {"", "."}
            or native == self.root
            or native == self.input_root
        ):
            relative = PurePosixPath()
        else:
            relative = self.relative(value, label)
        descriptor = self._open_directory(relative, label)
        try:
            identity = _identity(os.fstat(descriptor))
        except OSError as error:
            close_descriptor(descriptor, suppress_errors=True)
            raise CertificationIOError(
                f"unable to inspect {label}"
            ) from error
        return relative, descriptor, identity

    def read_snapshot(
        self,
        value: Path | PurePosixPath | str,
        label: str,
        max_bytes: int,
    ) -> FileSnapshot:
        relative = self.relative(value, label)
        parent = PurePosixPath(*relative.parts[:-1])
        parent_descriptor: int | None = None
        descriptor: int | None = None
        try:
            parent_descriptor = (
                os.dup(self.descriptor)
                if not parent.parts
                else self._open_directory(parent, label)
            )
            descriptor = os.open(
                relative.name,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=parent_descriptor,
            )
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise CertificationIOError(
                    f"{label} must be a regular file"
                )
            if before.st_size > max_bytes:
                raise CertificationIOError(
                    f"{label} exceeds its size limit"
                )
            remaining = max_bytes + 1
            chunks: list[bytes] = []
            while remaining:
                chunk = os.read(descriptor, min(1024 * 1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            after = os.fstat(descriptor)
            before_state = (
                before.st_dev,
                before.st_ino,
                before.st_size,
                before.st_mtime_ns,
            )
            after_state = (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            )
            if (
                before_state != after_state
                or len(data) != after.st_size
                or len(data) > max_bytes
            ):
                raise CertificationIOError(
                    f"{label} changed while it was read"
                )
        except CertificationIOError:
            raise
        except OSError as error:
            raise CertificationIOError(
                f"unable to read {label}"
            ) from error
        finally:
            close_descriptors(
                descriptor,
                parent_descriptor,
                suppress_errors=sys.exception() is not None,
            )
        return FileSnapshot(
            path=self.root.joinpath(*relative.parts),
            relative=relative,
            label=label,
            data=data,
            identity=_identity(after),
            size=after.st_size,
            mtime_ns=after.st_mtime_ns,
            sha256=sha256(data).hexdigest(),
            max_bytes=max_bytes,
        )

    def output_target(
        self,
        value: Path | PurePosixPath | str,
    ) -> OutputTarget:
        relative = self.relative(value, "output")
        if not relative.name or relative.name in {".", ".."}:
            raise CertificationIOError(
                "output must name a file inside repository root"
            )
        parent = PurePosixPath(*relative.parts[:-1])
        parent_descriptor: int | None = None
        try:
            parent_descriptor = (
                os.dup(self.descriptor)
                if not parent.parts
                else self._open_directory(parent, "output parent")
            )
            parent_status = os.fstat(parent_descriptor)
            try:
                target_status = os.stat(
                    relative.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                exists = False
                is_symlink = False
                target_exists = False
            else:
                exists = True
                is_symlink = stat.S_ISLNK(target_status.st_mode)
                if is_symlink:
                    try:
                        os.stat(relative.name, dir_fd=parent_descriptor)
                    except OSError:
                        target_exists = False
                    else:
                        target_exists = True
                else:
                    target_exists = True
        except CertificationIOError:
            raise
        except OSError as error:
            if parent_descriptor is not None:
                close_descriptor(
                    parent_descriptor,
                    suppress_errors=True,
                )
            raise CertificationIOError(
                "output parent must exist inside repository root"
            ) from error
        assert parent_descriptor is not None
        return OutputTarget(
            path=self.root.joinpath(*relative.parts),
            relative=relative,
            parent_relative=parent,
            name=relative.name,
            parent_descriptor=parent_descriptor,
            parent_identity=_identity(parent_status),
            exists=exists,
            is_symlink=is_symlink,
            symlink_target_exists=target_exists,
        )


def _native_rename_noreplace(
    parent_descriptor: int,
    source_name: str,
    destination_name: str,
) -> int:
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        try:
            rename = library.renameatx_np
        except AttributeError as error:
            raise ExclusivePublishUnavailable(
                "atomic no-clobber publication is unavailable"
            ) from error
        flag = 0x00000004
    elif sys.platform.startswith("linux"):
        try:
            rename = library.renameat2
        except AttributeError as error:
            raise ExclusivePublishUnavailable(
                "atomic no-clobber publication is unavailable"
            ) from error
        flag = 0x00000001
    else:
        raise ExclusivePublishUnavailable(
            "atomic no-clobber publication is unavailable"
        )
    rename.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    rename.restype = ctypes.c_int
    result = rename(
        parent_descriptor,
        os.fsencode(source_name),
        parent_descriptor,
        os.fsencode(destination_name),
        flag,
    )
    return 0 if result == 0 else ctypes.get_errno()


def require_exclusive_publish_capability(
    parent_descriptor: int | None = None,
) -> None:
    if parent_descriptor is None:
        # Loading the native function is the platform-level check used by
        # callers that do not yet have a target directory.
        _native_rename_noreplace(-1, "", "")
        return
    nonce = secrets.token_hex(16)
    source_name = f".certification-capability-source-{nonce}"
    destination_name = (
        f".certification-capability-destination-{nonce}"
    )
    probe_descriptor: int | None = None
    probe_identity: tuple[int, int] | None = None
    error_number: int | None = None
    entry_cleanup_failed = False
    close_failed = False
    try:
        probe_descriptor = os.open(
            source_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=parent_descriptor,
        )
        probe_status = os.fstat(probe_descriptor)
        probe_identity = _identity(probe_status)
        if (
            not stat.S_ISREG(probe_status.st_mode)
            or probe_status.st_nlink != 1
        ):
            raise CertificationIOError(
                "exclusive publication preflight identity changed"
            )
        error_number = _native_rename_noreplace(
            parent_descriptor,
            source_name,
            destination_name,
        )
    except CertificationIOError:
        raise
    except OSError as error:
        raise CertificationIOError(
            "unable to verify atomic no-clobber publication"
        ) from error
    finally:
        removed_owned_probe = False
        if probe_identity is not None:
            for name in (source_name, destination_name):
                removed_owned_probe = (
                    _remove_owned_output_with_descriptor(
                        parent_descriptor,
                        probe_descriptor,
                        name,
                        set(),
                    )
                    or removed_owned_probe
                )
            if not removed_owned_probe:
                entry_cleanup_failed = True
        for name in (source_name, destination_name):
            try:
                os.stat(
                    name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                pass
            except OSError:
                entry_cleanup_failed = True
            else:
                entry_cleanup_failed = True
        if probe_descriptor is not None:
            if not close_descriptor(
                probe_descriptor,
                suppress_errors=True,
            ):
                close_failed = True
    if entry_cleanup_failed:
        raise CertificationIOError(
            "unable to clean exclusive publication preflight; "
            "entry quarantined"
        )
    if close_failed and error_number == 0:
        raise CertificationIOError(
            "unable to close certification descriptor"
        )
    if error_number == 0:
        return
    assert error_number is not None
    unavailable_errors = {
        errno.EINVAL,
        errno.ENOENT,
        errno.ENOSYS,
        errno.EPERM,
    }
    for name in ("ENOTSUP", "EOPNOTSUPP"):
        value = getattr(errno, name, None)
        if value is not None:
            unavailable_errors.add(value)
    if error_number in unavailable_errors:
        raise ExclusivePublishUnavailable(
            "atomic no-clobber publication is unavailable"
        )
    raise CertificationIOError(
        "unable to verify atomic no-clobber publication"
    ) from OSError(
        error_number,
        "atomic output publication preflight failed",
    )


def rename_noreplace(
    parent_descriptor: int,
    source_name: str,
    destination_name: str,
) -> None:
    error_number = _native_rename_noreplace(
        parent_descriptor,
        source_name,
        destination_name,
    )
    if error_number == 0:
        return
    if error_number in (errno.EEXIST, errno.ENOTEMPTY):
        raise DestinationExists("output must not already exist")
    if error_number in {
        errno.EINVAL,
        errno.ENOSYS,
        getattr(errno, "ENOTSUP", errno.EINVAL),
        getattr(errno, "EOPNOTSUPP", errno.EINVAL),
    }:
        raise ExclusivePublishUnavailable(
            "atomic no-clobber publication is unavailable"
        )
    raise OSError(error_number, "atomic output publication failed")


def unlink_relative(parent_descriptor: int, name: str) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    unlink = library.unlinkat
    unlink.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
    unlink.restype = ctypes.c_int
    result = unlink(parent_descriptor, os.fsencode(name), 0)
    if result != 0:
        raise OSError(
            ctypes.get_errno(),
            "isolated output cleanup failed",
        )


def verify_temporary_publication_identity(
    parent_descriptor: int,
    temporary_descriptor: int,
    temporary_name: str,
    protected_identities: set[tuple[int, int]],
) -> None:
    descriptor_status = os.fstat(temporary_descriptor)
    name_status = os.stat(
        temporary_name,
        dir_fd=parent_descriptor,
        follow_symlinks=False,
    )
    identity = _identity(descriptor_status)
    if (
        not stat.S_ISREG(descriptor_status.st_mode)
        or not stat.S_ISREG(name_status.st_mode)
        or _identity(name_status) != identity
        or descriptor_status.st_nlink != 1
        or name_status.st_nlink != 1
        or identity in protected_identities
    ):
        raise CertificationIOError(
            "output publication identity changed"
        )


def verify_published_output(
    parent_descriptor: int,
    temporary_descriptor: int,
    target_name: str,
    content: bytes,
    protected_identities: set[tuple[int, int]],
) -> None:
    temporary_status = os.fstat(temporary_descriptor)
    temporary_identity = _identity(temporary_status)
    destination_status = os.stat(
        target_name,
        dir_fd=parent_descriptor,
        follow_symlinks=False,
    )
    if (
        not stat.S_ISREG(temporary_status.st_mode)
        or not stat.S_ISREG(destination_status.st_mode)
        or _identity(destination_status) != temporary_identity
        or temporary_status.st_nlink != 1
        or destination_status.st_nlink != 1
        or temporary_identity in protected_identities
    ):
        raise CertificationIOError(
            "output publication identity changed"
        )
    destination_descriptor: int | None = None
    try:
        destination_descriptor = os.open(
            target_name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_descriptor,
        )
        opened_status = os.fstat(destination_descriptor)
        if (
            not stat.S_ISREG(opened_status.st_mode)
            or _identity(opened_status) != temporary_identity
            or opened_status.st_nlink != 1
            or opened_status.st_size != len(content)
        ):
            raise CertificationIOError(
                "output publication identity changed"
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(destination_descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        published_content = b"".join(chunks)
        final_opened_status = os.fstat(destination_descriptor)
        final_destination_status = os.stat(
            target_name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (
            _identity(final_opened_status) != temporary_identity
            or final_opened_status.st_nlink != 1
            or final_opened_status.st_size != len(content)
            or not stat.S_ISREG(final_destination_status.st_mode)
            or _identity(final_destination_status) != temporary_identity
            or final_destination_status.st_nlink != 1
            or published_content != content
        ):
            raise CertificationIOError(
                "published output verification failed"
            )
    finally:
        if destination_descriptor is not None:
            close_descriptor(
                destination_descriptor,
                suppress_errors=sys.exception() is not None,
            )


def _isolate_name(
    parent_descriptor: int,
    name: str,
    rename: Callable[[int, str, str], None],
) -> str | None:
    for _attempt in range(100):
        isolated = f".certification-abandoned-{secrets.token_hex(12)}"
        try:
            rename(parent_descriptor, name, isolated)
            return isolated
        except DestinationExists:
            continue
        except CertificationIOError:
            return None
        except OSError:
            return None
    return None


def _remove_owned_output(
    parent_descriptor: int,
    isolated_name: str,
    owned_identity: tuple[int, int] | None,
    protected_identities: set[tuple[int, int]],
) -> bool:
    if owned_identity is None or owned_identity in protected_identities:
        return False
    descriptor: int | None = None
    try:
        status = os.stat(
            isolated_name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(status.st_mode)
            or _identity(status) != owned_identity
            or status.st_nlink != 1
        ):
            return False
        descriptor = os.open(
            isolated_name,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=parent_descriptor,
        )
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or _identity(opened) != owned_identity
            or opened.st_nlink != 1
        ):
            return False
        if not close_descriptor(
            descriptor,
            suppress_errors=True,
        ):
            return False
        descriptor = None
        unlink_relative(parent_descriptor, isolated_name)
        return True
    except OSError:
        return False
    finally:
        if descriptor is not None:
            close_descriptor(descriptor, suppress_errors=True)


def _remove_owned_output_with_descriptor(
    parent_descriptor: int,
    owned_descriptor: int | None,
    name: str,
    protected_identities: set[tuple[int, int]],
) -> bool:
    """Remove an owned name while its original fd remains retained."""
    if owned_descriptor is None:
        return False
    try:
        descriptor_status = os.fstat(owned_descriptor)
        name_status = os.stat(
            name,
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
    except OSError:
        return False
    identity = _identity(descriptor_status)
    if (
        not stat.S_ISREG(descriptor_status.st_mode)
        or not stat.S_ISREG(name_status.st_mode)
        or _identity(name_status) != identity
        or descriptor_status.st_nlink != 1
        or name_status.st_nlink != 1
        or identity in protected_identities
    ):
        return False
    try:
        unlink_relative(parent_descriptor, name)
    except OSError:
        return False
    return True


@dataclass(frozen=True)
class PublishHooks:
    rename_noreplace: Callable[[int, str, str], None]
    verify_published: Callable[
        [int, int, str, bytes, set[tuple[int, int]]],
        None,
    ]
    close_fd: Callable[[int], None]


def canonical_json_bytes(value: dict[str, object]) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def atomic_write_json(
    target: OutputTarget,
    value: dict[str, object],
    protected_identities: set[tuple[int, int]],
    revalidate: Callable[[], None],
    hooks: PublishHooks,
) -> None:
    content = canonical_json_bytes(value)
    parent_descriptor = target.parent_descriptor
    target.parent_descriptor = -1
    rollback_parent_descriptor: int | None = None
    temporary_descriptor: int | None = None
    temporary_name: str | None = None
    owned_identity: tuple[int, int] | None = None
    published = False
    try:
        revalidate()
        parent_status = os.fstat(parent_descriptor)
        if _identity(parent_status) != target.parent_identity:
            raise CertificationIOError(
                "output parent changed during validation"
            )
        try:
            os.stat(
                target.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            raise DestinationExists(
                "output must not already exist"
            )
        for _attempt in range(100):
            temporary_name = (
                f".{target.name}.tmp-{secrets.token_hex(12)}"
            )
            try:
                temporary_descriptor = os.open(
                    temporary_name,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=parent_descriptor,
                )
                break
            except FileExistsError:
                continue
        if temporary_descriptor is None:
            raise CertificationIOError(
                "unable to create unique temporary output"
            )
        owned_identity = _identity(os.fstat(temporary_descriptor))
        if owned_identity in protected_identities:
            raise CertificationIOError(
                "temporary output must not alias a protected input"
            )
        offset = 0
        while offset < len(content):
            written = os.write(temporary_descriptor, content[offset:])
            if written <= 0:
                raise OSError("short output write")
            offset += written
        os.fsync(temporary_descriptor)
        revalidate()
        verify_temporary_publication_identity(
            parent_descriptor,
            temporary_descriptor,
            temporary_name,
            protected_identities,
        )
        hooks.rename_noreplace(
            parent_descriptor,
            temporary_name,
            target.name,
        )
        published = True
        temporary_name = None
        hooks.verify_published(
            parent_descriptor,
            temporary_descriptor,
            target.name,
            content,
            protected_identities,
        )
        revalidate()
        os.fsync(parent_descriptor)

        rollback_parent_descriptor = os.dup(parent_descriptor)
        hooks.close_fd(temporary_descriptor)
        temporary_descriptor = None
        hooks.close_fd(parent_descriptor)
        parent_descriptor = -1
        close_descriptor(
            rollback_parent_descriptor,
            suppress_errors=True,
        )
        rollback_parent_descriptor = None
    except Exception as error:
        cleanup_parent = (
            rollback_parent_descriptor
            if rollback_parent_descriptor is not None
            else (
                parent_descriptor
                if parent_descriptor >= 0
                else None
            )
        )
        isolated_names: list[str] = []
        if cleanup_parent is not None and cleanup_parent >= 0:
            if published:
                isolated = _isolate_name(
                    cleanup_parent,
                    target.name,
                    hooks.rename_noreplace,
                )
                if isolated is not None:
                    isolated_names.append(isolated)
            if temporary_name is not None:
                isolated = _isolate_name(
                    cleanup_parent,
                    temporary_name,
                    hooks.rename_noreplace,
                )
                if isolated is not None:
                    isolated_names.append(isolated)
            isolated_names = [
                name
                for name in isolated_names
                if not _remove_owned_output(
                    cleanup_parent,
                    name,
                    owned_identity,
                    protected_identities,
                )
            ]
            try:
                os.fsync(cleanup_parent)
            except OSError:
                pass
        for descriptor in (
            temporary_descriptor,
            parent_descriptor if parent_descriptor >= 0 else None,
            rollback_parent_descriptor,
        ):
            if descriptor is not None:
                close_descriptor(descriptor, suppress_errors=True)
        if isolated_names:
            message = (
                str(error)
                if isinstance(error, CertificationIOError)
                else "unable to write output"
            )
            raise CertificationIOError(
                f"{message}; rollback entry quarantined"
            ) from error
        if isinstance(error, CertificationIOError):
            raise
        if isinstance(error, ValueError):
            raise CertificationIOError(str(error)) from error
        raise CertificationIOError(
            "unable to write output"
        ) from error
