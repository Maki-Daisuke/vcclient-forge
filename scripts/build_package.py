"""Validate and package existing application artifacts without building them."""

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

MAX_ARCHIVE_BYTES = 2 * 1024**3
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VERSION = json.loads((PROJECT_ROOT / "package.json").read_text(encoding="utf-8"))[
    "version"
].removeprefix("v")

NVIDIA_CUDA_PACKAGES = (
    "nvidia.cublas",
    "nvidia.cudnn",
    "nvidia.cufft",
    "nvidia.cuda_runtime",
    "nvidia.curand",
    "nvidia.cu13",
)
NVIDIA_BINARY_PATTERNS = ("*.dll", "*.dylib", "lib*.so", "lib*.so.*")
PYRNNOISE_BINARY_NAMES = ("rnnoise.dll", "librnnoise.dylib", "librnnoise.so")
PYRNNOISE_EXCLUDED_MODULES = ("pyrnnoise", "audiolab", "av", "matplotlib")
BUILD_ONLY_EXCLUDED_MODULES = ("astraf0",)


def requires_nvidia_wheel_binaries(edition: str) -> bool:
    return edition == "nvidia"


def has_openvino_plugin(runtime_dir: Path) -> bool:
    for d in runtime_dir.rglob("site-packages/onnxruntime_ep_openvino"):
        if d.is_dir():
            return True
    return False


def has_webgpu_plugin(runtime_dir: Path) -> bool:
    for d in runtime_dir.rglob("site-packages/onnxruntime_ep_webgpu"):
        if d.is_dir():
            return True
    return False


def has_tensorrt_rtx_plugin(runtime_dir: Path) -> bool:
    for d in runtime_dir.rglob("site-packages/onnxruntime_ep_nv_tensorrt_rtx"):
        if d.is_dir():
            return True
    return False


def has_mlx_plugin(runtime_dir: Path) -> bool:
    for d in runtime_dir.rglob("site-packages/onnxruntime_ep_mlx"):
        if d.is_dir():
            return True
    return False


def collect_nvidia_binary_args(runtime_dir: Path) -> list[str]:
    found: list[tuple[str, str]] = []
    for nvidia_dir in sorted(runtime_dir.rglob("site-packages/nvidia")):
        if not nvidia_dir.is_dir():
            continue
        base = nvidia_dir.parent
        for pat in NVIDIA_BINARY_PATTERNS:
            for f in sorted(nvidia_dir.rglob(pat)):
                if f.is_file() or f.is_symlink():
                    dest = f.parent.relative_to(base).as_posix()
                    found.append((str(f), dest))
    args: list[str] = []
    for src, dest in dict.fromkeys(found):
        args.extend(["--add-binary", f"{src}:{dest}"])
    return args


def collect_pyrnnoise_binary_args(runtime_dir: Path) -> list[str]:
    found: list[str] = []
    for pyrnnoise_dir in sorted(runtime_dir.rglob("site-packages/pyrnnoise")):
        if not pyrnnoise_dir.is_dir():
            continue
        for name in PYRNNOISE_BINARY_NAMES:
            candidate = pyrnnoise_dir / name
            if candidate.is_file() or candidate.is_symlink():
                found.append(str(candidate))
    args: list[str] = []
    for src in dict.fromkeys(found):
        args.extend(["--add-binary", f"{src}:pyrnnoise"])
    return args


def get_platform_tag() -> str:
    system = platform.system().lower()
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        arch = "x64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64"
    else:
        arch = machine

    if system == "windows":
        return f"win-{arch}"
    elif system == "darwin":
        return f"mac-{arch}"
    elif system == "linux":
        return f"linux-{arch}"
    return f"{system}-{arch}"


def run_cmd(
    cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None
) -> None:
    print(f"[RUN] {' '.join(str(c) for c in cmd)}")
    res = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {res.returncode}: {' '.join(str(c) for c in cmd)}"
        )


def find_7z_binary() -> str:
    for cmd in ("7z", "7za", "7zz"):
        p = shutil.which(cmd)
        if p:
            return p
    raise RuntimeError(
        "7-Zip executable ('7z', '7za', or '7zz') was not found in PATH."
    )


def get_build_dir(edition: str, python_version: str) -> Path:
    return (
        PROJECT_ROOT
        / "build"
        / "packaging"
        / f"{get_platform_tag()}-{edition}_{python_version}"
    )


def prepare_astraf0_onnx(runtime_python: Path, build_dir: Path) -> Path:
    out_path = build_dir / "assets" / "astraf0.onnx"
    export_script = Path(__file__).resolve().parent / "export_astraf0.py"
    run_cmd(
        [
            str(runtime_python),
            str(export_script),
            "--output",
            str(out_path),
        ],
        cwd=PROJECT_ROOT,
    )
    return out_path


def freeze_backend(edition: str, python_version: str = "3.14") -> Path:
    build_dir = get_build_dir(edition, python_version)
    manifest = build_dir / "backend-manifest.json"
    manifest.unlink(missing_ok=True)
    runtime_dir = build_dir / ".venv"
    runtime_python = runtime_dir / (
        "Scripts/python.exe" if platform.system() == "Windows" else "bin/python"
    )

    if not runtime_dir.exists():
        print(">>> 1. Creating isolated build environment with uv...")
        run_cmd(
            ["uv", "venv", str(runtime_dir), "--python", python_version]
        )
    else:
        print(">>> 1. Reusing isolated build environment...")

    print(f">>> 2. Installing build dependencies for edition '{edition}'...")
    backend_dir = PROJECT_ROOT / "backend"
    env = os.environ.copy()
    env["VIRTUAL_ENV"] = str(runtime_dir.resolve())
    run_cmd(
        [
            "uv",
            "sync",
            "--locked",
            "--active",
            "--extra",
            edition,
            "--no-dev",
            "--group",
            "build",
            "--no-install-project",
            "--python",
            python_version,
        ],
        cwd=backend_dir,
        env=env,
    )

    astraf0_onnx = prepare_astraf0_onnx(runtime_python, build_dir)
    print(">>> 3. Freezing backend with PyInstaller (onedir)...")
    freeze_command = [
        str(runtime_python),
        "-m",
        "PyInstaller",
        "--onedir",
        "--noupx",
        "--noconfirm",
        "--optimize",
        "1",
        "--name",
        "main",
        "--distpath",
        str(build_dir / "dist"),
        "--workpath",
        str(build_dir / "work"),
        "--specpath",
        str(build_dir),
        "--paths",
        str(backend_dir),
        "--add-data",
        f"{PROJECT_ROOT / 'package.json'}:vcclient",
        "--add-data",
        f"{astraf0_onnx}:vcclient/assets",
        "--collect-submodules",
        "uvicorn",
        "--hidden-import",
        "vcclient.server.vcserver_websocket",
        "--hidden-import",
        "vcclient.voice_changer.slot_manager.onnx_exporter",
    ]
    for excluded in (*PYRNNOISE_EXCLUDED_MODULES, *BUILD_ONLY_EXCLUDED_MODULES):
        freeze_command.extend(["--exclude-module", excluded])
    freeze_command.extend(collect_pyrnnoise_binary_args(runtime_dir))
    if requires_nvidia_wheel_binaries(edition):
        for package in ("nvidia.cu13", "nvidia.cudnn"):
            freeze_command.extend(
                ["--hidden-import", package, "--collect-binaries", package]
            )
        freeze_command.extend(collect_nvidia_binary_args(runtime_dir))
    if has_openvino_plugin(runtime_dir):
        freeze_command.extend(["--collect-all", "onnxruntime_ep_openvino"])
    if has_webgpu_plugin(runtime_dir):
        freeze_command.extend(["--collect-all", "onnxruntime_ep_webgpu"])
    if has_tensorrt_rtx_plugin(runtime_dir):
        freeze_command.extend(["--collect-all", "onnxruntime_ep_nv_tensorrt_rtx"])
    if has_mlx_plugin(runtime_dir):
        freeze_command.extend(["--collect-all", "onnxruntime_ep_mlx"])
    freeze_command.append(str(backend_dir / "main.py"))
    run_cmd(freeze_command, cwd=PROJECT_ROOT, env=env)
    frozen = build_dir / "dist" / "main"
    executable = frozen / ("main.exe" if platform.system() == "Windows" else "main")
    if (
        not executable.is_file()
        or executable.stat().st_size == 0
        or not (frozen / "_internal").is_dir()
    ):
        raise FileNotFoundError(f"Incomplete PyInstaller output: {frozen}")
    files = {
        path.relative_to(frozen).as_posix(): path.stat().st_size
        for path in sorted(frozen.rglob("*"))
        if path.is_file()
    }
    if not any(name.startswith("_internal/") for name in files):
        raise FileNotFoundError(
            f"PyInstaller runtime files are missing: {frozen / '_internal'}"
        )
    manifest.write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
    return frozen


def validate_artifacts(edition: str, python_version: str) -> tuple[Path, Path]:
    build_dir = get_build_dir(edition, python_version)
    frozen = build_dir / "dist" / "main"
    manifest = build_dir / "backend-manifest.json"
    missing: list[str] = []
    executable = frozen / ("main.exe" if platform.system() == "Windows" else "main")
    if not executable.is_file() or executable.stat().st_size == 0:
        missing.append(str(executable))
    if not (frozen / "_internal").is_dir():
        missing.append(str(frozen / "_internal"))
    if not manifest.is_file():
        missing.append(str(manifest))
    else:
        files = json.loads(manifest.read_text(encoding="utf-8"))
        if (
            not isinstance(files, dict)
            or not files
            or not all(isinstance(size, int) and size >= 0 for size in files.values())
            or not any(name.startswith("_internal/") for name in files)
        ):
            raise ValueError(
                f"Invalid backend build manifest: {manifest}; run npm run build -- --edition {edition}"
            )
        for name, size in files.items():
            artifact = frozen / name
            if not artifact.resolve().is_relative_to(frozen.resolve()):
                raise ValueError(f"Invalid backend artifact path: {name}")
            if not artifact.is_file() or artifact.stat().st_size != size:
                missing.append(str(artifact))

    frontend = PROJECT_ROOT / "frontend" / "dist"
    frontend_manifest = frontend / ".vite" / "manifest.json"
    required_frontend = {Path("index.html"), Path(".vite/manifest.json")}
    if frontend_manifest.is_file():
        entries = json.loads(frontend_manifest.read_text(encoding="utf-8"))
        if not isinstance(entries, dict) or not any(
            isinstance(entry, dict) and entry.get("isEntry") for entry in entries.values()
        ):
            raise ValueError(f"Invalid frontend build manifest: {frontend_manifest}")
        for entry in entries.values():
            if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
                raise ValueError(f"Invalid frontend build manifest: {frontend_manifest}")
            for name in [entry["file"], *entry.get("css", []), *entry.get("assets", [])]:
                artifact = frontend / name
                if not artifact.resolve().is_relative_to(frontend.resolve()):
                    raise ValueError(f"Invalid frontend artifact path: {name}")
                required_frontend.add(Path(name))
    missing.extend(
        str(frontend / relative)
        for relative in sorted(required_frontend)
        if not (frontend / relative).is_file()
    )
    desktop_name = (
        "vcclient-forge.exe" if platform.system() == "Windows" else "vcclient-forge"
    )
    desktop = PROJECT_ROOT / "desktop" / "bin" / desktop_name
    if not desktop.is_file() or desktop.stat().st_size == 0:
        missing.append(str(desktop))
    for name in ("start.bat", "start.sh", "README.md", "LICENSE"):
        if not (PROJECT_ROOT / name).is_file():
            missing.append(str(PROJECT_ROOT / name))
    if missing:
        raise FileNotFoundError(
            "Missing or incomplete package artifacts:\n"
            + "\n".join(missing)
            + f"\nRun npm run build -- --edition {edition} before npm run package."
        )
    return frozen, desktop


def build_package(
    edition: str,
    python_version: str = "3.14",
    output_dir: Path | None = None,
    skip_archive: bool = False,
) -> Path:
    output_dir = (output_dir or PROJECT_ROOT / "dist").resolve()
    package_name = f"vcclient-{get_platform_tag()}-{edition}-v{VERSION}"
    package_dir = output_dir / package_name
    archive_path = output_dir / f"{package_name}.7z"
    if package_dir.exists() or archive_path.exists():
        raise FileExistsError(
            f"Package already exists; choose a new --output-dir: {package_dir}"
        )
    print(f">>> Freezing backend for edition '{edition}'...")
    freeze_backend(edition, python_version)
    frozen, desktop_executable = validate_artifacts(edition, python_version)
    seven_zip = None if skip_archive else find_7z_binary()
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(frozen, package_dir, symlinks=True)

    print(">>> Copying validated distribution assets...")
    copy_targets = [
        "frontend/dist",
        "start.bat",
        "start.sh",
        "LICENSE",
    ]
    if (PROJECT_ROOT / "MacStart.command").is_file():
        copy_targets.append("MacStart.command")

    for item in copy_targets:
        src = PROJECT_ROOT / item
        dst = package_dir / item
        if src.is_dir():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                src,
                dst,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "*.pyc",
                    ".venv",
                    ".pytest_cache",
                    ".ruff_cache",
                ),
            )
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    readme_txt = PROJECT_ROOT / "docs" / "README.txt"
    if readme_txt.is_file():
        shutil.copy2(readme_txt, package_dir / "README.txt")
        readme_ja = PROJECT_ROOT / "docs" / "README_ja.txt"
        if readme_ja.is_file():
            shutil.copy2(readme_ja, package_dir / "README_ja.txt")
    elif (PROJECT_ROOT / "README.md").is_file():
        shutil.copy2(PROJECT_ROOT / "README.md", package_dir / "README.md")

    # Ensure empty modules and model_dir directories exist
    (package_dir / "modules").mkdir(exist_ok=True)
    (package_dir / "model_dir").mkdir(exist_ok=True)

    shutil.copy2(desktop_executable, package_dir / desktop_executable.name)

    if skip_archive:
        print(f"\n[OK] Package directory created at: {package_dir}")
        return package_dir

    assert seven_zip is not None
    print(f">>> Creating 7z archive via {seven_zip} (multi-threaded LZMA2)...")
    # -mx=5: balanced high compression ratio and speed
    # -md=32m: 32MB dictionary size (keeps RAM usage safe <= ~1.5GB across threads)
    # -mmt=4: limit to 4 threads to prevent OOM on high-core-count machines
    threads = min(os.cpu_count() or 4, 4)
    run_cmd(
        [
            seven_zip,
            "a",
            "-t7z",
            "-mx=5",
            "-md=32m",
            "-snl",
            f"-mmt={threads}",
            archive_path.name,
            package_name,
        ],
        cwd=output_dir,
    )

    archive_bytes = archive_path.stat().st_size
    if archive_bytes >= MAX_ARCHIVE_BYTES:
        raise RuntimeError(
            f"Archive must be smaller than 2 GiB: {archive_path} ({archive_bytes} bytes)"
        )
    size_mb = archive_bytes / (1024 * 1024)
    size_gib = archive_bytes / (1024 * 1024 * 1024)
    print("\n[OK] Build complete!")
    print(f"Archive: {archive_path}")
    print(f"Size:    {size_mb:.1f} MiB ({size_gib:.3f} GiB)\n")
    return archive_path


def main():
    parser = argparse.ArgumentParser(
        description="Validate and package an existing build"
    )
    parser.add_argument(
        "--edition",
        type=str,
        default="standard",
        choices=["standard", "nvidia"],
        help="Target edition (standard, nvidia, default: standard)",
    )
    parser.add_argument(
        "--python-version",
        type=str,
        default="3.14",
        help="Python version for the build environment (default: 3.14)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: dist/)",
    )
    parser.add_argument(
        "--skip-archive",
        action="store_true",
        help="Skip 7z archive creation (leave directory unpacked)",
    )
    args = parser.parse_args()

    build_package(
        edition=args.edition,
        python_version=args.python_version,
        output_dir=args.output_dir,
        skip_archive=args.skip_archive,
    )


if __name__ == "__main__":
    main()
