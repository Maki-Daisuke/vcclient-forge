import argparse
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    mp.freeze_support()

# Let OpenMP workers sleep between audio chunks. Set this before importing native runtimes.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

# Ensure standard I/O is unbuffered so supervisor processes (like Tauri) receive lines immediately
os.environ["PYTHONUNBUFFERED"] = "1"
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True, write_through=True)
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(line_buffering=True, write_through=True)
    except Exception:
        pass

# Ensure the project root is in sys.path regardless of execution context
_here = Path(__file__).parent.resolve()
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))


def parse_server_args(argv: list[str] | None = None) -> argparse.Namespace:
    from vcclient.const import VERSION

    parser = argparse.ArgumentParser(description=f"VCClient {VERSION} (pure-ONNX backend)")
    parser.add_argument("command", nargs="?", default="server", help=argparse.SUPPRESS)
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Binding host address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=18888, help="Server port (default: 18888)")
    args = parser.parse_args(argv)
    if args.command in ("--help", "-h", "help"):
        parser.print_help()
        raise SystemExit(0)
    if args.command != "server":
        parser.error(f"Unknown command: {args.command}")
    return args


def run_export_onnx(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="main export-onnx",
        description="Convert an RVC PyTorch (.pth) checkpoint to ONNX (.onnx)",
    )
    parser.add_argument("input_pth", type=Path, help="Input .pth checkpoint file path")
    parser.add_argument("output_onnx", type=Path, help="Output .onnx model file path")
    args = parser.parse_args(argv)

    from vcclient.exception import VCClientError
    from vcclient.voice_changer.slot_manager.onnx_exporter import export_pth_to_onnx

    try:
        export_pth_to_onnx(args.input_pth, args.output_onnx)
    except VCClientError as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 2
    except Exception as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["export-onnx"]:
        raise SystemExit(run_export_onnx(sys.argv[2:]))
    parse_server_args(sys.argv[1:])
    if getattr(sys, "frozen", False):
        os.chdir(Path(sys.executable).resolve().parent)

from vcclient.app_status import is_app_stopping, stop_app, wait_for_stop
from vcclient.const import VERSION
from vcclient.device import (
    FALLBACK_CHUNK_SEC,
    get_device,
    recommend_compute_device_and_chunk,
    reload_device_catalog,
)
from vcclient.exception import VCClientError
from vcclient.initializer import (
    _check_and_download_initial_samples,
    _check_and_download_rvc_modules,
)
from vcclient.logger import init_logger, logger
from vcclient.server.vcserver import VCServer
from vcclient.voice_changer.audio_device_manager import reload_audio_devices
from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager
from vcclient.voice_changer.model_catalog import list_models, set_all_models_chunk_sec
from vcclient.voice_changer.settings_manager import (
    persist_auto_selected_compute_device,
    persist_measured_default_chunk_sec,
)
from vcclient.voice_changer.slot_manager.legacy_recovery import recover_legacy_model_order
from vcclient.voice_changer.sounddevice_loader import is_port_audio_error
from vcclient.voice_changer.voice_change_manager.local_voice_changer_interface import LocalVoiceChangerInterface
from vcclient.voice_changer.voice_change_manager.voice_changer import VoiceChanger
from vcclient.voice_changer.voice_changer_const import ConfigFile, ModelDir


def start_server(
    host: str = "0.0.0.0",
    port: int = 18888,
):
    def handle_shutdown_signal(signum, frame):
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, signal.SIG_DFL)
        stop_app()

    signal.signal(signal.SIGINT, handle_shutdown_signal)
    signal.signal(signal.SIGTERM, handle_shutdown_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, handle_shutdown_signal)

    init_logger()
    from vcclient.process_priority import disable_power_throttling, set_above_normal_priority

    disable_power_throttling()
    set_above_normal_priority()
    logger.info("VCClient Forge v%s", VERSION)
    print(f"VCClient Forge v{VERSION}", flush=True)

    recover_legacy_model_order(ModelDir, ConfigFile)
    first_start = not ConfigFile.exists()
    if first_start:
        ConfigurationManager.get_instance(defer_initial_save=True)
    _check_and_download_rvc_modules()
    list_models()
    _check_and_download_initial_samples()
    if is_app_stopping():
        return

    reload_device_catalog()
    if not first_start:
        ConfigurationManager.get_instance().reload()
    try:
        reload_audio_devices()
    except VCClientError as e:
        logger.warning("Audio devices are unavailable; local audio I/O is disabled until reloaded: %s", e)

    conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
    if first_start or conf.compute_device_key is None:
        try:
            selected_device, recommended_chunk_sec = recommend_compute_device_and_chunk()
        except LookupError:
            logger.warning("Skipping initial device selection: the initial model is unavailable.")
            print("Initial model is unavailable; automatic device selection skipped.", flush=True)
        except Exception as e:
            logger.warning("Automatic compute device selection failed: %s", e, exc_info=True)
            persist_measured_default_chunk_sec(get_device(0), FALLBACK_CHUNK_SEC)
        else:
            persist_auto_selected_compute_device(selected_device, recommended_chunk_sec)
            if first_start:
                set_all_models_chunk_sec(recommended_chunk_sec)

    vcserver = VCServer(
        host=host,
        port=port,
    )
    vcserver_port = vcserver.start()

    deadline = time.monotonic() + 30
    while not vcserver.server.started:
        if is_app_stopping():
            return
        if vcserver.server_thread is not None and not vcserver.server_thread.is_alive():
            detail = f": {vcserver.startup_error}" if vcserver.startup_error is not None else ""
            raise RuntimeError(f"Backend failed to listen; check whether the port is already in use{detail}")
        if time.monotonic() >= deadline:
            raise TimeoutError("Backend did not become ready within the startup timeout")
        time.sleep(0.05)

    base_url = f"http://localhost:{vcserver_port}"
    print("-" * 50, flush=True)
    print(f" Application: {base_url}", flush=True)
    print(f" API Docs:    {base_url}/docs", flush=True)
    print("-" * 50, flush=True)
    print("Please press Ctrl+C once to exit vcclient.", flush=True)

    from vcclient.voice_changer.session_manager import is_session_starting_or_running
    from vcclient.voice_changer.session_manager.session_manager import report_audio_failure

    err_msg = ""
    while not is_app_stopping():
        try:
            conf = ConfigurationManager.get_instance().get_voice_changer_configuration()
            local_voice_changer_interface = LocalVoiceChangerInterface.get_instance()
            if local_voice_changer_interface.local_voice_changer_enabled is True and (
                conf.voice_changer_input_mode == "server" or is_session_starting_or_running()
            ):
                local_voice_changer_interface.run()
            if is_app_stopping():
                break
            wait_for_stop(0.3)
        except KeyboardInterrupt:
            err_msg = "KeyboardInterrupt"
            break
        except Exception as e:
            if is_port_audio_error(e):
                err_msg = f"sound device error:{e}"
                logger.error("sound device error: %s", e, exc_info=True)
                wasapi_not_supported_msg = (
                    "If you are using WASAPI or ASIO, your device might not be compatible with it. "
                    "Please try using MME instead."
                )
                logger.error(wasapi_not_supported_msg)
                print(err_msg)
                print(f" {wasapi_not_supported_msg} ")
            else:
                err_msg = f"Error:{e}"
                logger.error("Runtime error: %s", e, exc_info=True)
                print(err_msg)
            local_voice_changer_interface.stop()
            report_audio_failure(e)
            time.sleep(1)

    print("terminate vcclient... (press Ctrl+C again to force exit)", flush=True)

    try:
        stop_app()
        vcserver.stop()
        VoiceChanger.get_instance().stop_convert_chunk_bulk()
    except KeyboardInterrupt:
        print("\nforce exit vcclient.", flush=True)
        os._exit(1)


def main():
    mp.freeze_support()
    if sys.argv[1:2] == ["export-onnx"]:
        raise SystemExit(run_export_onnx(sys.argv[2:]))

    args = parse_server_args()

    start_server(
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
