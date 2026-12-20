from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from vcclient.exception import ERROR_CODE_MODULE_NOT_FOUND, VCClientError
from vcclient.voice_changer.data_types.data_types import ModuleInfo
from vcclient.voice_changer.data_types.module_manager_data_types import ModuleDownloadStatus
from vcclient.voice_changer.module_manager import get_module_filepath, get_modules, reload_modules
from vcclient.voice_changer.module_manager import module_manager as module_manager_mod
from vcclient.voice_changer.module_manager.module_manager import _download


class _FakeHttpResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        total = sum(len(chunk) for chunk in chunks)
        self.headers = {"content-length": str(total)}

    def iter_content(self, chunk_size: int = 1048576):
        del chunk_size
        yield from self._chunks


@pytest.mark.parametrize(
    ("existing_bytes", "incoming_chunks", "expected_payload", "fail_done_callback", "expect_valid_file"),
    [
        # Fresh download whose SHA-256 mismatches expected hash: deletes file and reports error.
        (None, [b"corrupted_or_incomplete_data"], b"expected_authentic_module_bytes", False, False),
        # Pre-existing corrupted file on disk is flagged invalid and replaced by valid re-download.
        (b"stale_corrupted_on_disk", [b"authentic_", b"module_v2"], b"authentic_module_v2", False, True),
        # Fresh download matching SHA-256 reports done and preserves file.
        (None, [b"valid_complete_data"], b"valid_complete_data", False, True),
        # UI/WebSocket callback exception after hash validation passes still preserves validated file on disk.
        (None, [b"valid_complete_data"], b"valid_complete_data", True, True),
    ],
)
def test_download_verifies_real_sha256_hash_and_manages_file_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_bytes: bytes | None,
    incoming_chunks: list[bytes],
    expected_payload: bytes,
    fail_done_callback: bool,
    expect_valid_file: bool,
) -> None:
    save_path = tmp_path / "module.onnx"
    if existing_bytes is not None:
        save_path.write_bytes(existing_bytes)

    expected_hash = hashlib.sha256(expected_payload).hexdigest()
    test_module = ModuleInfo(
        id="test_module.onnx",
        display_name="Test Module",
        url="https://example.invalid/test_module.onnx",
        save_to=save_path,
        hash=expected_hash,
    )
    monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [test_module])
    monkeypatch.setattr(module_manager_mod, "_status_initialized", False)

    if existing_bytes is not None:
        reload_modules()
        initial_status = get_modules()[0]
        assert initial_status.downloaded is True
        assert initial_status.valid is False

    monkeypatch.setattr(module_manager_mod.requests, "get", lambda *_a, **_k: _FakeHttpResponse(incoming_chunks))

    statuses: list[ModuleDownloadStatus] = []

    def callback(status: ModuleDownloadStatus) -> None:
        statuses.append(status)
        if fail_done_callback and status.status == "done":
            raise RuntimeError("Simulated completion notification failure")

    _download(target_module=test_module, callback=callback)

    assert any(s.status == "validating" for s in statuses)
    if expect_valid_file:
        assert statuses[-1].status == "done"
        assert save_path.read_bytes() == expected_payload
        reload_modules()
        assert get_modules()[0].valid is True
    else:
        assert statuses[-1].status == "error"
        assert "Hash validation failed" in str(statuses[-1].error_message)
        assert not any(s.status == "done" for s in statuses)
        assert not save_path.exists()


def test_get_module_filepath_returns_registered_path_and_rejects_unknown_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_path = tmp_path / "registered.onnx"
    module = ModuleInfo(
        id="registered.onnx",
        display_name="Registered",
        url="https://example.invalid/registered.onnx",
        save_to=save_path,
        hash=hashlib.sha256(b"").hexdigest(),
    )
    monkeypatch.setattr(module_manager_mod, "REGISTERED_MODULES", [module])

    assert get_module_filepath("registered.onnx") == save_path

    with pytest.raises(VCClientError) as exc_info:
        get_module_filepath("unregistered.onnx")
    assert exc_info.value.info.code == ERROR_CODE_MODULE_NOT_FOUND
