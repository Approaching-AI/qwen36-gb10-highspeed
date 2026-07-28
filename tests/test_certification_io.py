from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

import qwen36_repro.certification_io as certification_io
from qwen36_repro.certification_io import (
    CertificationIOError,
    DestinationExists,
    ExclusivePublishUnavailable,
    PublishHooks,
    RootedRepository,
    atomic_write_json,
    rename_noreplace,
    require_exclusive_publish_capability,
    verify_published_output,
)


def test_component_walk_rejects_intermediate_symlink(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (outside / "evidence.json").write_text("{}\n", encoding="utf-8")
    (root / "artifacts").symlink_to(outside, target_is_directory=True)
    repository = RootedRepository(root)
    try:
        with pytest.raises(
            CertificationIOError,
            match="inside repository",
        ):
            repository.read_snapshot(
                "artifacts/evidence.json",
                "evidence",
                1024,
            )
    finally:
        repository.close()


def test_absolute_input_accepts_repository_symlink_spelling(
    tmp_path: Path,
) -> None:
    real_root = tmp_path / "real-repo"
    real_root.mkdir()
    alias_root = tmp_path / "repo-alias"
    alias_root.symlink_to(real_root, target_is_directory=True)
    evidence = real_root / "evidence.json"
    evidence.write_text("{}\n", encoding="utf-8")
    repository = RootedRepository(alias_root)
    try:
        snapshot = repository.read_snapshot(
            alias_root / "evidence.json",
            "evidence",
            1024,
        )
        assert snapshot.data == b"{}\n"
    finally:
        repository.close()


def test_bounded_snapshot_rejects_sparse_file_before_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    oversized = root / "oversized.json"
    with oversized.open("wb") as handle:
        handle.truncate(4097)
    repository = RootedRepository(root)

    def unexpected_read(
        _descriptor: int,
        _size: int,
    ) -> bytes:
        raise AssertionError("oversized input must not be read")

    monkeypatch.setattr(os, "read", unexpected_read)
    try:
        with pytest.raises(
            CertificationIOError,
            match="size limit",
        ):
            repository.read_snapshot(
                "oversized.json",
                "oversized evidence",
                4096,
            )
    finally:
        repository.close()


def test_root_setup_closes_descriptor_when_inspection_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    original_open = os.open
    original_fstat = os.fstat
    opened: list[int] = []

    def capture_open(*args: object, **kwargs: object) -> int:
        descriptor = original_open(*args, **kwargs)
        opened.append(descriptor)
        return descriptor

    monkeypatch.setattr(os, "open", capture_open)
    monkeypatch.setattr(
        os,
        "fstat",
        lambda _descriptor: (_ for _ in ()).throw(
            OSError("injected fstat failure")
        ),
    )

    with pytest.raises(CertificationIOError):
        RootedRepository(root)

    assert len(opened) == 1
    with pytest.raises(OSError) as raised:
        original_fstat(opened[0])
    assert raised.value.errno == errno.EBADF


def test_directory_setup_closes_descriptor_when_inspection_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    (root / "run").mkdir(parents=True)
    repository = RootedRepository(root)
    original_fstat = os.fstat
    calls = 0
    failed_descriptor: int | None = None

    def fail_second_fstat(descriptor: int) -> os.stat_result:
        nonlocal calls, failed_descriptor
        calls += 1
        if calls == 2:
            failed_descriptor = descriptor
            raise OSError("injected fstat failure")
        return original_fstat(descriptor)

    monkeypatch.setattr(os, "fstat", fail_second_fstat)
    try:
        with pytest.raises(
            CertificationIOError,
            match="unable to inspect",
        ):
            repository.open_directory("run", "run")
        assert failed_descriptor is not None
        with pytest.raises(OSError) as raised:
            original_fstat(failed_descriptor)
        assert raised.value.errno == errno.EBADF
    finally:
        repository.close()


def test_close_descriptor_failure_is_typed_and_path_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "descriptor.txt"
    path.write_text("value\n", encoding="utf-8")
    descriptor = os.open(path, os.O_RDONLY)
    original_close = os.close

    def close_then_fail(value: int) -> None:
        original_close(value)
        raise OSError("injected close failure with private path")

    monkeypatch.setattr(os, "close", close_then_fail)

    with pytest.raises(
        CertificationIOError,
        match="unable to close certification descriptor",
    ) as raised:
        certification_io.close_descriptor(descriptor)

    assert str(tmp_path) not in str(raised.value)


def test_managed_descriptor_preserves_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "descriptor.txt"
    path.write_text("value\n", encoding="utf-8")
    descriptor = os.open(path, os.O_RDONLY)
    original_close = os.close

    def close_then_fail(value: int) -> None:
        original_close(value)
        raise OSError("injected close failure")

    monkeypatch.setattr(os, "close", close_then_fail)

    with pytest.raises(CertificationIOError, match="primary validation"):
        with certification_io.managed_descriptor(descriptor):
            raise CertificationIOError("primary validation failure")


def test_output_parent_descriptor_remains_anchored_after_rename(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    parent = root / "private/run"
    parent.mkdir(parents=True)
    repository = RootedRepository(root)
    target = repository.output_target("private/run/evidence.json")
    moved = root / "private/run-original"
    parent.rename(moved)
    parent.mkdir()
    descriptor = os.open(
        "anchored.txt",
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
        dir_fd=target.parent_descriptor,
    )
    os.close(descriptor)
    try:
        assert (moved / "anchored.txt").is_file()
        assert not (parent / "anchored.txt").exists()
    finally:
        target.close()
        repository.close()


def test_repository_root_can_be_opened_as_a_directory(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    repository = RootedRepository(root)
    relative, descriptor, identity = repository.open_directory(
        ".",
        "repository root",
    )
    try:
        assert relative.parts == ()
        assert identity == repository.identity
    finally:
        os.close(descriptor)
        repository.close()


def test_relative_paths_reject_explicit_parent_traversal(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    repository = RootedRepository(root)
    try:
        with pytest.raises(
            CertificationIOError,
            match="inside repository",
        ):
            repository.relative(
                root / "artifacts/../evidence.json",
                "evidence",
            )
    finally:
        repository.close()


def test_capability_failure_has_a_typed_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "qwen36_repro.certification_io.sys.platform",
        "unsupported",
    )
    with pytest.raises(ExclusivePublishUnavailable):
        require_exclusive_publish_capability()


def test_filesystem_capability_failure_has_a_typed_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    repository = RootedRepository(root)
    monkeypatch.setattr(
        "qwen36_repro.certification_io._native_rename_noreplace",
        lambda *_args: errno.ENOSYS,
    )
    try:
        with pytest.raises(ExclusivePublishUnavailable):
            require_exclusive_publish_capability(
                repository.descriptor
            )
    finally:
        repository.close()


def test_preflight_operating_system_error_is_controlled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    repository = RootedRepository(root)
    monkeypatch.setattr(
        "qwen36_repro.certification_io._native_rename_noreplace",
        lambda *_args: errno.EACCES,
    )
    try:
        with pytest.raises(
            CertificationIOError,
            match="unable to verify",
        ):
            require_exclusive_publish_capability(
                repository.descriptor
            )
    finally:
        repository.close()


def test_preflight_cleanup_never_unlinks_substituted_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    protected = root / "protected.txt"
    protected.write_text("protected\n", encoding="utf-8")
    repository = RootedRepository(root)
    original_native = certification_io._native_rename_noreplace

    def substitute_after_probe(
        parent_descriptor: int,
        source: str,
        destination: str,
    ) -> int:
        result = original_native(
            parent_descriptor,
            source,
            destination,
        )
        if result == 0 and source.startswith(
            ".certification-capability-source-"
        ):
            os.rename(
                destination,
                ".attacker-stash",
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
            os.rename(
                "protected.txt",
                destination,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
        return result

    monkeypatch.setattr(
        "qwen36_repro.certification_io._native_rename_noreplace",
        substitute_after_probe,
    )
    try:
        with pytest.raises(
            CertificationIOError,
            match="quarantined",
        ):
            require_exclusive_publish_capability(
                repository.descriptor
            )
        protected_entries = [
            path
            for path in root.iterdir()
            if path.read_bytes() == b"protected\n"
        ]
        assert len(protected_entries) == 1
        assert (root / ".attacker-stash").exists()
    finally:
        repository.close()


def test_preflight_retained_close_failure_leaves_no_probe_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    repository = RootedRepository(root)
    original_open = os.open
    original_close = os.close
    capability_descriptors: list[int] = []
    failed = False

    def capture_capability_open(
        path: str | os.PathLike[str],
        *args: object,
        **kwargs: object,
    ) -> int:
        descriptor = original_open(path, *args, **kwargs)
        if os.fspath(path).startswith(".certification-capability-"):
            capability_descriptors.append(descriptor)
        return descriptor

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if (
            capability_descriptors
            and descriptor == capability_descriptors[0]
            and not failed
        ):
            failed = True
            raise OSError(
                "injected capability retained close failure"
            )

    monkeypatch.setattr(os, "open", capture_capability_open)
    monkeypatch.setattr(os, "close", close_then_fail)

    try:
        with pytest.raises(CertificationIOError):
            require_exclusive_publish_capability(
                repository.descriptor
            )
        assert failed
        assert not list(root.glob(".certification-capability-*"))
    finally:
        repository.close(suppress_errors=True)


def test_preflight_close_failure_does_not_mask_unsupported_primary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    repository = RootedRepository(root)
    original_open = os.open
    original_close = os.close
    probe_descriptor: int | None = None
    failed = False

    def capture_probe(
        path: str | os.PathLike[str],
        *args: object,
        **kwargs: object,
    ) -> int:
        nonlocal probe_descriptor
        descriptor = original_open(path, *args, **kwargs)
        if os.fspath(path).startswith(
            ".certification-capability-source-"
        ):
            probe_descriptor = descriptor
        return descriptor

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == probe_descriptor and not failed:
            failed = True
            raise OSError("injected retained close failure")

    monkeypatch.setattr(
        certification_io,
        "_native_rename_noreplace",
        lambda *_args: errno.EINVAL,
    )
    monkeypatch.setattr(os, "open", capture_probe)
    monkeypatch.setattr(os, "close", close_then_fail)

    try:
        with pytest.raises(ExclusivePublishUnavailable):
            require_exclusive_publish_capability(
                repository.descriptor
            )
        assert failed
        assert not list(root.glob(".certification-capability-*"))
    finally:
        repository.close(suppress_errors=True)


def test_snapshot_primary_change_error_survives_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    evidence = root / "evidence.json"
    evidence.write_text("{}\n", encoding="utf-8")
    repository = RootedRepository(root)
    original_open = os.open
    original_read = os.read
    original_close = os.close
    target_descriptor: int | None = None
    mutated = False
    failed = False

    def capture_evidence_open(
        path: str | os.PathLike[str],
        *args: object,
        **kwargs: object,
    ) -> int:
        nonlocal target_descriptor
        descriptor = original_open(path, *args, **kwargs)
        if os.fspath(path) == evidence.name:
            target_descriptor = descriptor
        return descriptor

    def mutate_after_read(descriptor: int, size: int) -> bytes:
        nonlocal mutated
        chunk = original_read(descriptor, size)
        if descriptor == target_descriptor and not mutated:
            evidence.write_bytes(evidence.read_bytes() + b" ")
            mutated = True
        return chunk

    def close_then_fail(descriptor: int) -> None:
        nonlocal failed
        original_close(descriptor)
        if descriptor == target_descriptor and not failed:
            failed = True
            raise OSError("injected snapshot close failure")

    monkeypatch.setattr(os, "open", capture_evidence_open)
    monkeypatch.setattr(os, "read", mutate_after_read)
    monkeypatch.setattr(os, "close", close_then_fail)

    try:
        with pytest.raises(
            CertificationIOError,
            match="changed while it was read",
        ):
            repository.read_snapshot(
                evidence,
                "evidence",
                1024,
            )
        assert mutated
        assert failed
    finally:
        repository.close(suppress_errors=True)


def test_exclusive_publication_has_typed_existing_destination(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    destination = root / "evidence.json"
    destination.write_text("existing\n", encoding="utf-8")
    repository = RootedRepository(root)
    target = repository.output_target("evidence.json")
    try:
        with pytest.raises(DestinationExists):
            atomic_write_json(
                target,
                {"schema_version": 1},
                set(),
                lambda: None,
                PublishHooks(
                    rename_noreplace=rename_noreplace,
                    verify_published=verify_published_output,
                    close_fd=os.close,
                ),
            )
        assert destination.read_text(encoding="utf-8") == "existing\n"
        assert not list(root.glob(".evidence.json.tmp-*"))
    finally:
        target.close()
        repository.close()
