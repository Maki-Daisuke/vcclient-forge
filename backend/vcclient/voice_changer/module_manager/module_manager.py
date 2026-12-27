import copy
import hashlib
import math
import os
import stat
import tempfile
from collections.abc import Callable
from pathlib import Path
from threading import Lock, Thread

import requests

from vcclient.logger import logger

from ...exception import ERROR_CODE_MODULE_NOT_FOUND, VCClientError
from ..data_types.data_types import DownloadSource, ModuleInfo, ModuleStatus
from ..data_types.module_manager_data_types import ModuleDownloadStatus
from ..voice_changer_const import ModuleDir, system_locale

ModuleDownloadCallback = Callable[[ModuleDownloadStatus], None]
ModuleDownloadListCallback = Callable[[list[ModuleDownloadStatus]], None]

__all__ = [
    "ModuleDownloadCallback",
    "ModuleDownloadListCallback",
    "REGISTERED_MODULES",
    "RVC_REQUIRED_MODULES",
    "download_module",
    "download_rvc_modules",
    "get_module_filepath",
    "get_modules",
    "is_rvc_ready",
    "reload_modules",
]


UseDownloadSource = "Default"

REGISTERED_MODULES: list[ModuleInfo] = [
    ModuleInfo(
        id="contentvec-f.onnx",
        display_name="contentvec-f.onnx",
        save_to=ModuleDir / Path("contentvec/contentvec-f.onnx"),
        hash="4b31ed3d95a568fab7952de923ff7f7d3d17128ea6fce69f665509d24c3156db",
    ),
    ModuleInfo(
        id="rinna_hubert_base-f.onnx",
        display_name="rinna_hubert_base-f.onnx",
        save_to=ModuleDir / Path("rinna_hubert/rinna_hubert_base-f.onnx"),
        hash="d00e262757fa1550faac53fa6140dad16ca75603a36ecfead468920a9f744a16",
    ),
    ModuleInfo(
        id="rmvpe_20231006.onnx",
        display_name="rmvpe_20231006.onnx",
        save_to=ModuleDir / Path("rmvpe/rmvpe_20231006.onnx"),
        hash="84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219",
    ),
    ModuleInfo(
        id="fcpe.onnx",
        display_name="fcpe.onnx",
        save_to=ModuleDir / Path("fcpe/fcpe.onnx"),
        hash="b7e4f3871b10641869b7ac5a2d56ed94deb37552c0336d77e17ad6e66760adf0",
    ),
]

DownloadSourceINFO: dict[str, DownloadSource] = {
    "Default": DownloadSource(
        Name="Default:Global-HuggingFace",
        url={
            "contentvec-f.onnx": "https://huggingface.co/wok000/vcclient_modules/resolve/main/contentvec/contentvec-f.onnx",
            "rinna_hubert_base-f.onnx": "https://huggingface.co/wok000/vcclient_modules/resolve/main/rinna_hubert/rinna_hubert_base-f.onnx",
            "rmvpe_20231006.onnx": "https://huggingface.co/wok000/vcclient_modules/resolve/main/rmvpe/rmvpe_20231006.onnx",
            "fcpe.onnx": "https://huggingface.co/gzivdo/fcpe-onnx/resolve/main/fcpe.onnx",
        },
    ),
    "CN": DownloadSource(
        Name="Mirror:China-Modelscope@HelloWorldCoder",
        url={
            "contentvec-f.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/contentvec/contentvec-f.onnx?view=false",
            "rinna_hubert_base-f.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/rinna_hubert/rinna_hubert_base-f.onnx?view=false",
            "rmvpe_20231006.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/rmvpe/rmvpe_20231006.onnx?view=false",
            "fcpe.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/fcpe/fcpe.onnx?view=false",
        },
        config={
            "RemoteIndex": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/index.json?view=false"
        },
    ),
}

RVC_REQUIRED_MODULES = [
    "contentvec-f.onnx",
    "rinna_hubert_base-f.onnx",
    "rmvpe_20231006.onnx",
    "fcpe.onnx",
]

_module_status_list: list[ModuleStatus] = []
_download_threads: dict[str, Thread | None] = {}
_status_initialized: bool = False


def _get_DownloadSource_updated_url(id: str) -> str | None:
    if DownloadSourceINFO[UseDownloadSource].config.get("RemoteIndex"):
        if DownloadSourceINFO[UseDownloadSource].RemoteIndex == {"None": "None"}:
            try:
                index_url = DownloadSourceINFO[UseDownloadSource].config["RemoteIndex"]
                response = requests.get(index_url, timeout=(10.0, 60.0))
                response.raise_for_status()
                DownloadSourceINFO[UseDownloadSource].RemoteIndex = response.json()
            except Exception as e:
                logger.error(
                    "Failed to fetch updated URL for module %s from DownloadSource %s: %s", id, UseDownloadSource, e
                )
        if id in DownloadSourceINFO[UseDownloadSource].RemoteIndex:
            updated_url = DownloadSourceINFO[UseDownloadSource].RemoteIndex[id].replace("/../", "/")
            return updated_url
    return None


def _get_target_module(id: str) -> ModuleInfo:
    for module in REGISTERED_MODULES:
        if module.id == id:
            return copy.copy(module)
    raise VCClientError(ERROR_CODE_MODULE_NOT_FOUND, f"Module {id} is not registered")


def _is_module_file_present(path: Path) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > 0


def get_module_filepath(id: str) -> Path:
    return _get_target_module(id).save_to


def reload_modules() -> None:
    global _module_status_list, _status_initialized
    _module_status_list = []
    for module_info in REGISTERED_MODULES:
        present = _is_module_file_present(module_info.save_to)
        _module_status_list.append(ModuleStatus(info=module_info, downloaded=present, valid=present))
    _status_initialized = True
    logger.info("Module status: %s", _module_status_list)


def get_modules() -> list[ModuleStatus]:
    global _status_initialized
    if not _status_initialized:
        reload_modules()
    return _module_status_list


def is_rvc_ready() -> bool:
    current_modules = get_modules()
    for module_id in RVC_REQUIRED_MODULES:
        status_match = [x for x in current_modules if x.info.id == module_id]
        if len(status_match) == 1:
            if not status_match[0].downloaded or not status_match[0].valid:
                return False
        else:
            return False
    return True


def _download_from_url(target_module: ModuleInfo, url: str, callback: ModuleDownloadCallback) -> None:
    tmp_path: Path | None = None
    try:
        with requests.get(url, stream=True, allow_redirects=True, timeout=(10.0, 60.0)) as req:
            req.raise_for_status()
            content_length_header = req.headers.get("content-length")
            content_length = int(content_length_header) if content_length_header is not None else 1073741824
            chunk_size = 1048576
            chunk_num = max(1, math.ceil(content_length / chunk_size))
            progress = 0.0
            chunk_index = 0
            hasher = hashlib.sha256()

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=target_module.save_to.parent,
                prefix=f".{target_module.save_to.name}.",
                suffix=".part",
                delete=False,
            ) as f:
                tmp_path = Path(f.name)
                for chunk in req.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    hasher.update(chunk)
                    chunk_index += 1
                    progress = min(1, round(chunk_index / chunk_num, 2))
                    callback(ModuleDownloadStatus(id=target_module.id, status="processing", progress=progress))

        callback(ModuleDownloadStatus(id=target_module.id, status="validating", progress=progress))

        actual_hash = hasher.hexdigest()
        if actual_hash != target_module.hash:
            logger.error("hash is not valid: valid:%s, incoming:%s", target_module.hash, actual_hash)
            raise RuntimeError(f"Hash validation failed for module: {target_module.id}")

        assert tmp_path is not None
        os.replace(tmp_path, target_module.save_to)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _download(target_module: ModuleInfo, callback: ModuleDownloadCallback) -> None:
    target_module.save_to.parent.mkdir(parents=True, exist_ok=True)
    targetID = target_module.id
    if (targetID in DownloadSourceINFO[UseDownloadSource].url) and (
        requests.head(
            DownloadSourceINFO[UseDownloadSource].url[targetID], timeout=(10.0, 60.0), allow_redirects=True
        ).status_code
        in [200, 201, 202, 204, 206]
    ):
        url = DownloadSourceINFO[UseDownloadSource].url[targetID]
    elif (updated_url := _get_DownloadSource_updated_url(targetID)) is not None and requests.head(
        updated_url, timeout=(10.0, 60.0), allow_redirects=True
    ).status_code in [200, 201, 202, 204, 206]:
        url = updated_url
    else:
        callback(
            ModuleDownloadStatus(
                id=target_module.id,
                status="notice",
                progress=0.0,
                error_message=f"URL is unuseable, changing...",
            )
        )
        foundsource = False
        for i in DownloadSourceINFO.keys():
            if i != UseDownloadSource:
                callback(
                    ModuleDownloadStatus(
                        id=target_module.id,
                        status="notice",
                        progress=0.0,
                        error_message=f"Trying source {DownloadSourceINFO[i].Name}",
                    )
                )
                if (targetID in DownloadSourceINFO[i].url) and (
                    requests.head(
                        DownloadSourceINFO[i].url[targetID], timeout=(10.0, 60.0), allow_redirects=True
                    ).status_code
                    in [200, 201, 202, 204, 206]
                ):
                    url = DownloadSourceINFO[i].url[targetID]
                    callback(
                        ModuleDownloadStatus(
                            id=target_module.id,
                            status="processing",
                            progress=0.0,
                        )
                    )
                    foundsource = True
                    break
        if not foundsource:
            logger.error("No download URL configured for module: %s", target_module.id)
            callback(
                ModuleDownloadStatus(
                    id=target_module.id,
                    status="error",
                    progress=1,
                    error_message=f"No download URL configured for module: {target_module.id}",
                )
            )
            return

    last_error: Exception | None = None

    try:
        _download_from_url(target_module, url, callback)
    except Exception as e:
        last_error = e
        target_module.save_to.unlink(missing_ok=True)


def download_module(id: str, callback: ModuleDownloadCallback) -> None:
    logger.info("Downloading module: %s", id)
    target_module = _get_target_module(id)

    for exist_thread_id, exist_thread in list(_download_threads.items()):
        if exist_thread is None or exist_thread.is_alive():
            continue
        exist_thread.join()
        _download_threads.pop(exist_thread_id)

    if id in _download_threads:
        logger.error("Already downloading: %s", id)
        callback(
            ModuleDownloadStatus(id=id, status="error", progress=1, error_message=f"module is already downloading {id}")
        )
        return None

    _download_threads[id] = None
    logger.info("Start downloading: %s", id)
    t = Thread(target=_download, args=(target_module, callback))
    t.start()
    _download_threads[id] = t


def download_rvc_modules(callback: ModuleDownloadListCallback) -> None:
    rvc_modules = [x for x in get_modules() if x.info.id in RVC_REQUIRED_MODULES and x.valid is False]
    status_dict = {x.info.id: ModuleDownloadStatus(id=x.info.id, status="processing", progress=0) for x in rvc_modules}
    lock = Lock()

    if rvc_modules:
        if system_locale in DownloadSourceINFO:
            global UseDownloadSource
            UseDownloadSource = system_locale
            print("Using DownloadSource: " + DownloadSourceINFO[UseDownloadSource].Name + " for download.", flush=True)

    def download_callback(status: ModuleDownloadStatus) -> None:
        with lock:
            status_dict[status.id] = status
            callback(list(status_dict.values()))

    if ModuleDir.is_dir():
        for stale_part in ModuleDir.rglob("*.part"):
            if stale_part.is_file():
                stale_part.unlink(missing_ok=True)

    for module in rvc_modules:
        download_module(module.info.id, download_callback)

    for threads in _download_threads.values():
        if threads is not None:
            threads.join()
    reload_modules()
