import importlib.util
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest


def load_builder(script_name: str = "build_package") -> ModuleType:
    script = Path(__file__).resolve().parents[2] / "scripts" / f"{script_name}.py"
    spec = importlib.util.spec_from_file_location(script_name, script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_artifacts(builder: ModuleType, mock_freeze: bool = True) -> Path:
    if mock_freeze:
        builder.freeze_backend = Mock()
    root = builder.PROJECT_ROOT
    frozen = builder.get_build_dir("standard", "3.14") / "dist" / "main"
    executable = "main.exe" if builder.platform.system() == "Windows" else "main"
    for name in (executable, "_internal/runtime.dll"):
        destination = frozen / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"backend")
    manifest = builder.get_build_dir("standard", "3.14") / "backend-manifest.json"
    manifest.write_text(json.dumps({executable: 7, "_internal/runtime.dll": 7}), encoding="utf-8")
    for name in ("index.html", "index.js", "945.index.js", "assets/image.png"):
        destination = root / "frontend/dist" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"frontend")
    frontend_manifest = root / "frontend/dist/.vite/manifest.json"
    frontend_manifest.parent.mkdir(parents=True, exist_ok=True)
    frontend_manifest.write_text(
        json.dumps(
            {"index.html": {"file": "index.js", "isEntry": True, "assets": ["945.index.js", "assets/image.png"]}}
        ),
        encoding="utf-8",
    )
    for name in ("start.bat", "start.sh", "README.md", "LICENSE"):
        (root / name).write_text("asset", encoding="utf-8")
    desktop_name = "vcclient-forge.exe" if builder.platform.system() == "Windows" else "vcclient-forge"
    desktop = root / "desktop/bin" / desktop_name
    desktop.parent.mkdir(parents=True, exist_ok=True)
    desktop.write_bytes(b"desktop")
    return frozen


def test_find_modern_7zip_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder.shutil, "which", lambda command: "/usr/bin/7zz" if command == "7zz" else None)
    assert builder.find_7z_binary() == "/usr/bin/7zz"


@pytest.mark.parametrize("edition", ["standard", "nvidia"])
def test_backend_freezes_isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edition: str) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(builder.platform, "system", lambda: "Windows")
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
        commands.append(cmd)
        if "PyInstaller" in cmd:
            frozen = Path(cmd[cmd.index("--distpath") + 1]) / "main"
            (frozen / "_internal").mkdir(parents=True)
            (frozen / "_internal/runtime.dll").write_bytes(b"runtime")
            (frozen / "main.exe").write_bytes(b"backend")

    monkeypatch.setattr(builder, "run_cmd", fake_run)
    package = builder.freeze_backend(edition)

    assert (package / "main.exe").is_file()
    assert (package / "_internal").is_dir()
    assert not (package / "runtime").exists()
    assert not (package / "backend").exists()
    manifest = builder.get_build_dir(edition, "3.14") / "backend-manifest.json"
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"_internal/runtime.dll": 7, "main.exe": 7}
    assert "--locked" in commands[1]
    assert commands[1][commands[1].index("--group") + 1] == "build"
    freeze = next(cmd for cmd in commands if "PyInstaller" in cmd)
    assert "--onedir" in freeze
    assert freeze[freeze.index("--optimize") + 1] == "1"
    assert not Path(freeze[0]).is_relative_to(package)
    assert str(tmp_path / "package.json") + ":vcclient" in freeze
    assert "vcclient.server.vcserver_websocket" in freeze
    assert "vcclient.voice_changer.slot_manager.onnx_exporter" in freeze
    for excluded in ("pyrnnoise", "audiolab", "av", "matplotlib"):
        idx = freeze.index(excluded)
        assert freeze[idx - 1] == "--exclude-module"
    assert "engineio.async_drivers.asgi" not in freeze
    assert ("nvidia.cudnn" in freeze) == (edition == "nvidia")
    assert ("nvidia.cu13" in freeze) == (edition == "nvidia")


def test_linux_webgpu_plugin_is_collected_when_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(builder.platform, "system", lambda: "Linux")

    plugin_dir = builder.get_build_dir("standard", "3.14") / ".venv/lib/python3.14/site-packages/onnxruntime_ep_webgpu"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
        commands.append(cmd)
        if "PyInstaller" in cmd:
            frozen = Path(cmd[cmd.index("--distpath") + 1]) / "main"
            (frozen / "_internal").mkdir(parents=True)
            (frozen / "_internal/libonnxruntime_providers_webgpu.so").write_bytes(b"so")
            (frozen / "main").write_bytes(b"backend")

    monkeypatch.setattr(builder, "run_cmd", fake_run)
    builder.freeze_backend("standard")
    freeze = next(cmd for cmd in commands if "PyInstaller" in cmd)
    assert "onnxruntime_ep_webgpu" in freeze


def test_nvidia_tensorrt_rtx_plugin_is_collected_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(builder.platform, "system", lambda: "Windows")

    plugin_dir = builder.get_build_dir("nvidia", "3.14") / ".venv/Lib/site-packages/onnxruntime_ep_nv_tensorrt_rtx"
    plugin_dir.mkdir(parents=True, exist_ok=True)
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
        commands.append(cmd)
        if "PyInstaller" in cmd:
            frozen = Path(cmd[cmd.index("--distpath") + 1]) / "main"
            (frozen / "_internal").mkdir(parents=True)
            (frozen / "_internal/onnxruntime_providers_nv_tensorrt_rtx.dll").write_bytes(b"dll")
            (frozen / "main.exe").write_bytes(b"backend")

    monkeypatch.setattr(builder, "run_cmd", fake_run)
    builder.freeze_backend("nvidia")
    freeze = next(cmd for cmd in commands if "PyInstaller" in cmd)
    assert "onnxruntime_ep_nv_tensorrt_rtx" in freeze


def test_linux_nvidia_bundles_nvidia_wheel_binaries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    builder = load_builder()
    for arch in ("x86_64", "aarch64"):
        monkeypatch.setattr(builder.platform, "system", lambda: "Linux")
        monkeypatch.setattr(builder.platform, "machine", lambda a=arch: a)
        assert builder.requires_nvidia_wheel_binaries("nvidia")
        assert not builder.requires_nvidia_wheel_binaries("standard")

    cudnn_lib = tmp_path / ".venv/lib/python3.14/site-packages/nvidia/cudnn/lib/libcudnn.so.9"
    cudnn_lib.parent.mkdir(parents=True, exist_ok=True)
    cudnn_lib.write_bytes(b"cudnn")
    assert builder.collect_nvidia_binary_args(tmp_path / ".venv") == [
        "--add-binary",
        f"{cudnn_lib}:nvidia/cudnn/lib",
    ]


def test_collects_only_pyrnnoise_shared_library(tmp_path: Path) -> None:
    builder = load_builder()
    pkg_dir = tmp_path / ".venv/Lib/site-packages/pyrnnoise"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    dll = pkg_dir / "rnnoise.dll"
    dll.write_bytes(b"rnnoise")
    (pkg_dir / "pyrnnoise.py").write_text("import audiolab\n", encoding="utf-8")
    assert builder.collect_pyrnnoise_binary_args(tmp_path / ".venv") == [
        "--add-binary",
        f"{dll}:pyrnnoise",
    ]


@pytest.mark.parametrize("existing_artifact", ["directory", "archive"])
def test_existing_package_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing_artifact: str
) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    package = tmp_path / "dist" / f"vcclient-{builder.get_platform_tag()}-standard-v{builder.VERSION}"
    package.parent.mkdir(parents=True)
    if existing_artifact == "directory":
        package.mkdir()
    else:
        package.with_suffix(package.suffix + ".7z").touch()
    with pytest.raises(FileExistsError, match="choose a new --output-dir"):
        builder.build_package("standard", skip_archive=True)


@pytest.mark.parametrize("archive_limit, succeeds", [(2, True), (1, False)])
def test_archive_size_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, archive_limit: int, succeeds: bool) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(builder, "MAX_ARCHIVE_BYTES", archive_limit)
    monkeypatch.setattr(builder, "find_7z_binary", lambda: "7z")
    monkeypatch.setattr(builder, "freeze_backend", lambda *a, **kw: None)
    prepare_artifacts(builder)

    def fake_run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
        assert cmd[0] == "7z"
        assert "-snl" in cmd
        assert cwd is not None
        expected_name = f"vcclient-{builder.get_platform_tag()}-standard-v{builder.VERSION}"
        assert cmd[-2] == f"{expected_name}.7z"
        assert cmd[-1] == expected_name
        (cwd / cmd[-2]).write_bytes(b"x")

    monkeypatch.setattr(builder, "run_cmd", fake_run)
    if succeeds:
        assert builder.build_package("standard").suffix == ".7z"
    else:
        with pytest.raises(RuntimeError, match="smaller than 2 GiB"):
            builder.build_package("standard")


def test_frozen_frontend_is_next_to_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vcclient.server import server_const

    monkeypatch.setattr(server_const.sys, "frozen", True, raising=False)
    monkeypatch.setattr(server_const.sys, "executable", str(tmp_path / "relocated" / "main.exe"))
    assert server_const.get_frontend_path() == tmp_path / "relocated" / "frontend" / "dist"


def test_desktop_package_keeps_complete_backend_next_to_tauri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(builder.platform, "system", lambda: "Windows")
    frozen = prepare_artifacts(builder)
    commands = Mock(side_effect=AssertionError("Packaging must not build anything"))
    monkeypatch.setattr(builder, "run_cmd", commands)
    package = builder.build_package("standard", skip_archive=True)
    assert package.name == f"vcclient-{builder.get_platform_tag()}-standard-v{builder.VERSION}"
    assert (package / "vcclient-forge.exe").read_bytes() == b"desktop"
    assert (package / "main.exe").read_bytes() == b"backend"
    assert (package / "_internal").is_dir()
    assert (package / "frontend/dist/945.index.js").is_file()
    assert (package / "modules").is_dir()
    assert (package / "model_dir").is_dir()
    assert (frozen / "main.exe").is_file()
    commands.assert_not_called()
    second = builder.build_package("standard", output_dir=tmp_path / "another-output", skip_archive=True)
    assert (second / "main.exe").is_file()


@pytest.mark.parametrize("system", ["Linux", "Darwin"])
def test_non_windows_package_includes_desktop_and_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str
) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(builder.platform, "system", lambda: system)
    prepare_artifacts(builder)
    monkeypatch.setattr(builder, "run_cmd", Mock(side_effect=AssertionError("Must not build")))
    package = builder.build_package("standard", skip_archive=True)
    assert package.name == f"vcclient-{builder.get_platform_tag()}-standard-v{builder.VERSION}"
    assert (package / "main").is_file()
    assert (package / "vcclient-forge").read_bytes() == b"desktop"
    assert not (package / "vcclient-forge.exe").exists()


@pytest.mark.parametrize(
    "missing_path",
    [
        "desktop/bin/vcclient-forge.exe",
        "frontend/dist/index.html",
        "frontend/dist/index.js",
        "frontend/dist/945.index.js",
        "frontend/dist/assets/image.png",
        "start.bat",
        "LICENSE",
        "build/packaging/{platform}-standard_3.14/backend-manifest.json",
        "build/packaging/{platform}-standard_3.14/dist/main/main.exe",
        "build/packaging/{platform}-standard_3.14/dist/main/_internal/runtime.dll",
    ],
)
def test_missing_artifact_fails_before_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_path: str
) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(builder.platform, "system", lambda: "Windows")
    prepare_artifacts(builder)
    (tmp_path / missing_path.format(platform=builder.get_platform_tag())).unlink()
    commands = Mock()
    monkeypatch.setattr(builder, "run_cmd", commands)
    with pytest.raises(FileNotFoundError, match="Run npm run build"):
        builder.build_package("standard")
    commands.assert_not_called()
    assert not (tmp_path / "dist").exists()


def test_package_rejects_truncated_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    frozen = prepare_artifacts(builder)
    (frozen / "_internal/runtime.dll").write_bytes(b"broken")
    with pytest.raises(FileNotFoundError, match="runtime.dll"):
        builder.build_package("standard", skip_archive=True)


def test_backend_cli_syncs_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    backend_builder = load_builder("build_backend")
    commands = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(backend_builder.subprocess, "run", commands)
    monkeypatch.setattr("sys.argv", ["build_backend.py", "--edition", "nvidia", "--python-version", "3.14"])
    backend_builder.main()
    commands.assert_called_once_with(
        ["uv", "sync", "--project", "backend", "--extra", "nvidia", "--python", "3.14"],
        cwd=backend_builder.PROJECT_ROOT,
        check=False,
    )


@pytest.mark.parametrize("action", ["build", "build-backend"])
def test_package_cli_rejects_build_actions(monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    builder = load_builder()
    package = Mock()
    monkeypatch.setattr(builder, "build_package", package)
    monkeypatch.setattr("sys.argv", ["build_package.py", action])
    with pytest.raises(SystemExit) as error:
        builder.main()
    assert error.value.code == 2
    package.assert_not_called()


def test_failed_rebuild_invalidates_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    prepare_artifacts(builder, mock_freeze=False)
    monkeypatch.setattr(builder, "run_cmd", Mock(side_effect=RuntimeError("build failed")))
    with pytest.raises(RuntimeError, match="build failed"):
        builder.freeze_backend("standard")
    assert not (builder.get_build_dir("standard", "3.14") / "backend-manifest.json").exists()


def test_package_automatically_invokes_freeze_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    monkeypatch.setattr(builder, "PROJECT_ROOT", tmp_path)
    prepare_artifacts(builder)
    freeze_mock = Mock()
    monkeypatch.setattr(builder, "freeze_backend", freeze_mock)
    builder.build_package("standard", skip_archive=True)
    freeze_mock.assert_called_once_with("standard", "3.14")


@pytest.mark.parametrize(
    "arguments, expected_port",
    [
        (["main.exe"], 18888),
        (["main.exe", "server"], 18888),
        (["main.py", "--port", "19999"], 19999),
    ],
)
def test_main_starts_server_with_parsed_arguments(
    monkeypatch: pytest.MonkeyPatch, arguments: list[str], expected_port: int
) -> None:
    import main as entrypoint

    start_server_mock = Mock()
    monkeypatch.setattr(entrypoint, "start_server", start_server_mock)
    monkeypatch.setattr(entrypoint.mp, "freeze_support", Mock())
    monkeypatch.setattr(entrypoint.sys, "argv", arguments)

    entrypoint.main()

    start_server_mock.assert_called_once()
    assert start_server_mock.call_args.kwargs["port"] == expected_port


def test_main_dispatches_export_onnx_subcommand(monkeypatch: pytest.MonkeyPatch) -> None:
    import main as entrypoint

    export_mock = Mock(return_value=0)
    start_server_mock = Mock()
    monkeypatch.setattr(entrypoint, "run_export_onnx", export_mock)
    monkeypatch.setattr(entrypoint, "start_server", start_server_mock)
    monkeypatch.setattr(entrypoint.mp, "freeze_support", Mock())
    monkeypatch.setattr(entrypoint.sys, "argv", ["main.exe", "export-onnx", "in.pth", "out.onnx"])

    with pytest.raises(SystemExit) as error:
        entrypoint.main()

    assert error.value.code == 0
    export_mock.assert_called_once_with(["in.pth", "out.onnx"])
    start_server_mock.assert_not_called()


def test_const_get_version_reads_package_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vcclient import const

    package_json = tmp_path / "package.json"
    package_json.write_text(json.dumps({"version": "9.9.9-test"}), encoding="utf-8")
    monkeypatch.setattr(const, "HERE", tmp_path / "backend" / "vcclient")
    (tmp_path / "backend" / "vcclient").mkdir(parents=True)

    assert const.get_version() == "9.9.9-test"
