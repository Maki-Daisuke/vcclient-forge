from __future__ import annotations

import hashlib
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

import pytest

from vcclient.exception import ERROR_CODE_MODULE_NOT_FOUND, VCClientError
from vcclient.voice_changer.data_types.data_types import ModuleInfo
from vcclient.voice_changer.data_types.module_manager_data_types import ModuleDownloadStatus
from vcclient.voice_changer.module_manager import (
    REGISTERED_MODULES,
    RVC_REQUIRED_MODULES,
    download_rvc_modules,
    get_module_filepath,
    get_modules,
    reload_modules,
)
from vcclient.voice_changer.module_manager import module_manager as module_manager_mod
from vcclient.voice_changer.module_manager.module_manager import _download


@dataclass
class _MirrorServer:
    base_url: str
    requested_paths: list[str] = field(default_factory=list)


@contextmanager
def _start_mirror_server(
    *,
    ok_payload: bytes,
    chunks: list[bytes] | None = None,
) -> Iterator[_MirrorServer]:
    requested_paths: list[str] = []
    lock = Lock()
    served_chunks = chunks if chunks is not None else [ok_payload]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with lock:
                requested_paths.append(self.path)

            if self.path == "/fail-503":
                body = b"mirror unavailable"
                self.send_response(503)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/corrupt-200":
                body = b"corrupted_mirror_bytes"
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/partial-drop":
                partial = ok_payload[: max(1, len(ok_payload) // 2)]
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(ok_payload) + 1024))
                self.end_headers()
                try:
                    self.wfile.write(partial)
                    self.wfile.flush()
                except OSError:
                    pass
                self.close_connection = True
                return

            if self.path == "/chunks":
                total = sum(len(chunk) for chunk in served_chunks)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(total))
                self.end_headers()
                for chunk in served_chunks:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                return

            if self.path == "/ok":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(ok_payload)))
                self.end_headers()
                self.wfile.write(ok_payload)
                return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _MirrorServer(base_url=f"http://127.0.0.1:{port}", requested_paths=requested_paths)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_registered_modules_have_huggingface_and_modelscope_mirrors() -> None:
    by_id = {module.id: module for module in REGISTERED_MODULES}
    for module_id in RVC_REQUIRED_MODULES:
        assert module_id in by_id
        module = by_id[module_id]
        assert len(module.urls) == 2
        assert module.urls[0].startswith("https://huggingface.co/")
        assert module.urls[1].startswith(
            "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/"
        )
        assert module.urls[1].endswith(f"/{module.id}")


@pytest.mark.parametrize(
    ("existing_bytes", "incoming_chunks", "expected_payload", "fail_done_callback", "expect_success"),
    [
        # Fresh download whose SHA-256 mismatches expected hash: never creates save_path and cleans up .part file.
        (None, [b"corrupted_or_incomplete_data"], b"expected_authentic_module_bytes", False, False),
        # Fresh single-chunk download matching SHA-256 stages to .part before atomically placing save_path.
        (None, [b"valid_complete_data"], b"valid_complete_data", False, True),
        # Fresh multi-chunk download matching SHA-256 streams hash verification and places save_path atomically.
        (None, [b"authentic_", b"module_v2"], b"authentic_module_v2", False, True),
        # UI/WebSocket callback exception after atomic placement still preserves validated file on disk.
        (None, [b"valid_complete_data"], b"valid_complete_data", True, True),
        # Failed re-download against an existing verified file preserves the existing file and removes .part.
        (b"existing_verified_module", [b"corrupted_update_data"], b"expected_new_module_bytes", False, False),
        # Valid re-download atomically replaces an existing file on disk.
        (b"existing_old_module", [b"authentic_", b"module_v2"], b"authentic_module_v2", False, True),
    ],
    ids=[
        "fresh_hash_mismatch",
        "fresh_single_chunk_ok",
        "fresh_multi_chunk_ok",
        "done_callback_exception_preserves_file",
        "existing_file_preserved_on_hash_mismatch",
        "existing_file_replaced_atomically_on_ok",
    ],
)
def test_download_verifies_real_sha256_hash_and_manages_file_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_bytes: bytes | None,
    incoming_chunks: list[bytes],
    expected_payload: bytes,
    fail_done_callback: bool,
    expect_success: bool,
) -> None:
    save_path = tmp_path / "module.onnx"
    if existing_bytes is not None:
        save_path.write_bytes(existing_bytes)

    expected_hash = hashlib.sha256(expected_payload).hexdigest()
    with _start_mirror_server(ok_payload=expected_payload, chunks=incoming_chunks) as mirror:
        test_module = ModuleInfo(
            id="test_module.onnx",
            display_name="Test Module",
            urls=[f"{mirror.base_url}/chunks"],
            save_to=save_path,
            hash=expected_hash,
        )
        monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [test_module])
        monkeypatch.setattr(module_manager_mod, "_status_initialized", False)

        statuses: list[ModuleDownloadStatus] = []
        observed_save_path_during_processing: list[bytes | None] = []

        def callback(status: ModuleDownloadStatus) -> None:
            statuses.append(status)
            if status.status == "processing":
                observed_save_path_during_processing.append(save_path.read_bytes() if save_path.exists() else None)
            if fail_done_callback and status.status == "done":
                raise RuntimeError("Simulated completion notification failure")

        _download(target_module=test_module, callback=callback)
        assert mirror.requested_paths == ["/chunks"]

    assert observed_save_path_during_processing
    assert all(state == existing_bytes for state in observed_save_path_during_processing)
    assert any(s.status == "validating" for s in statuses)
    assert list(tmp_path.glob("*.part")) == []

    if expect_success:
        assert statuses[-1].status == "done"
        assert save_path.read_bytes() == expected_payload
        reload_modules()
        status_after = get_modules()[0]
        assert status_after.downloaded is True
        assert status_after.valid is True
    else:
        assert statuses[-1].status == "error"
        assert "Hash validation failed" in str(statuses[-1].error_message)
        assert not any(s.status == "done" for s in statuses)
        if existing_bytes is None:
            assert not save_path.exists()
        else:
            assert save_path.read_bytes() == existing_bytes


def test_reload_modules_checks_presence_without_rehashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_path = tmp_path / "present_module.onnx"
    test_module = ModuleInfo(
        id="present_module.onnx",
        display_name="Present Module",
        urls=["https://example.invalid/present_module.onnx"],
        save_to=save_path,
        hash=hashlib.sha256(b"different_hash_unused_on_reload").hexdigest(),
    )
    monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [test_module])
    monkeypatch.setattr(module_manager_mod, "_status_initialized", False)

    # 1. Missing file -> downloaded=False, valid=False
    reload_modules()
    missing_status = get_modules()[0]
    assert missing_status.downloaded is False
    assert missing_status.valid is False

    # 2. Empty 0-byte file -> downloaded=False, valid=False
    save_path.write_bytes(b"")
    reload_modules()
    empty_status = get_modules()[0]
    assert empty_status.downloaded is False
    assert empty_status.valid is False

    # 3. Non-empty regular file -> downloaded=True, valid=True without invoking SHA-256
    save_path.write_bytes(b"non-empty-onnx-bytes")

    def fail_sha256(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("reload_modules must not compute SHA-256 on startup")

    monkeypatch.setattr(hashlib, "sha256", fail_sha256)
    reload_modules()
    present_status = get_modules()[0]
    assert present_status.downloaded is True
    assert present_status.valid is True


@pytest.mark.parametrize(
    ("paths", "expected_requested", "expect_success"),
    [
        (["/ok", "/fail-503"], ["/ok"], True),
        (["/corrupt-200", "/ok"], ["/corrupt-200", "/ok"], True),
        (["/fail-503", "/corrupt-200", "/ok"], ["/fail-503", "/corrupt-200", "/ok"], True),
        (["/partial-drop", "/ok"], ["/partial-drop", "/ok"], True),
        (["/fail-503", "/corrupt-200"], ["/fail-503", "/corrupt-200"], False),
        (["/corrupt-200", "/fail-503"], ["/corrupt-200", "/fail-503"], False),
    ],
)
def test_download_falls_back_sequentially_across_mirrors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paths: list[str],
    expected_requested: list[str],
    expect_success: bool,
) -> None:
    expected_payload = b"verified-mirror-module-payload-bytes"
    save_path = tmp_path / "mirror_module.onnx"

    with _start_mirror_server(ok_payload=expected_payload) as mirror:
        test_module = ModuleInfo(
            id="mirror_module.onnx",
            display_name="Mirror Module",
            urls=[f"{mirror.base_url}{path}" for path in paths],
            save_to=save_path,
            hash=hashlib.sha256(expected_payload).hexdigest(),
        )
        monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [test_module])
        monkeypatch.setattr(module_manager_mod, "_status_initialized", False)

        statuses: list[ModuleDownloadStatus] = []
        _download(target_module=test_module, callback=statuses.append)

        assert mirror.requested_paths == expected_requested

    retry_resets = [s for s in statuses if s.status == "processing" and s.progress == 0]
    assert len(retry_resets) == len(expected_requested) - 1
    if expect_success:
        assert statuses[-1].status == "done"
        assert save_path.read_bytes() == expected_payload
    else:
        assert statuses[-1].status == "error"
        assert not any(s.status == "done" for s in statuses)
        assert not save_path.exists()
    assert list(tmp_path.glob("*.part")) == []


def test_download_falls_back_after_tcp_connection_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_payload = b"verified-mirror-module-payload-bytes"
    save_path = tmp_path / "refused_fallback_module.onnx"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]

    with _start_mirror_server(ok_payload=expected_payload) as mirror:
        test_module = ModuleInfo(
            id="refused_fallback_module.onnx",
            display_name="Refused Fallback Module",
            urls=[f"http://127.0.0.1:{closed_port}/unreachable", f"{mirror.base_url}/ok"],
            save_to=save_path,
            hash=hashlib.sha256(expected_payload).hexdigest(),
        )
        monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [test_module])
        monkeypatch.setattr(module_manager_mod, "_status_initialized", False)

        statuses: list[ModuleDownloadStatus] = []
        _download(target_module=test_module, callback=statuses.append)

        assert mirror.requested_paths == ["/ok"]

    retry_resets = [s for s in statuses if s.status == "processing" and s.progress == 0]
    assert len(retry_resets) == 1
    assert statuses[-1].status == "done"
    assert save_path.read_bytes() == expected_payload
    assert list(tmp_path.glob("*.part")) == []


def test_download_rvc_modules_cleans_up_stale_part_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_payload = b"fresh-verified-module-payload"
    save_path = tmp_path / "sub_a" / "target_module.onnx"
    stale_part_a = tmp_path / "sub_a" / ".target_module.onnx.stale123.part"
    stale_part_legacy = tmp_path / "legacy_sub" / ".old_module.onnx.stale456.part"
    keep_file = tmp_path / "other" / "keep.onnx"

    stale_part_a.parent.mkdir(parents=True, exist_ok=True)
    stale_part_legacy.parent.mkdir(parents=True, exist_ok=True)
    keep_file.parent.mkdir(parents=True, exist_ok=True)
    stale_part_a.write_bytes(b"abandoned-partial-download-a")
    stale_part_legacy.write_bytes(b"abandoned-partial-download-legacy")
    keep_file.write_bytes(b"keep-me")

    with _start_mirror_server(ok_payload=expected_payload) as mirror:
        test_module = ModuleInfo(
            id="target_module.onnx",
            display_name="Target Module",
            urls=[f"{mirror.base_url}/ok"],
            save_to=save_path,
            hash=hashlib.sha256(expected_payload).hexdigest(),
        )
        monkeypatch.setattr(module_manager_mod, "ModuleDir", tmp_path)
        monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [test_module])
        monkeypatch.setattr(module_manager_mod, "RVC_REQUIRED_MODULES", [test_module.id])
        monkeypatch.setattr(module_manager_mod, "_status_initialized", False)
        monkeypatch.setattr(module_manager_mod, "_download_threads", {})

        snapshots: list[list[ModuleDownloadStatus]] = []
        download_rvc_modules(snapshots.append)

        assert mirror.requested_paths == ["/ok"]

    assert save_path.read_bytes() == expected_payload
    assert list(tmp_path.rglob("*.part")) == []
    assert keep_file.read_bytes() == b"keep-me"
    assert get_modules()[0].valid is True


def test_get_module_filepath_returns_registered_path_and_rejects_unknown_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_path = tmp_path / "registered.onnx"
    module = ModuleInfo(
        id="registered.onnx",
        display_name="Registered",
        urls=["https://example.invalid/registered.onnx"],
        save_to=save_path,
        hash=hashlib.sha256(b"").hexdigest(),
    )
    monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [module])

    assert get_module_filepath("registered.onnx") == save_path

    with pytest.raises(VCClientError) as exc_info:
        get_module_filepath("unregistered.onnx")
    assert exc_info.value.info.code == ERROR_CODE_MODULE_NOT_FOUND
