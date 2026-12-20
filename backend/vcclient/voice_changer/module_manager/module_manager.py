import copy
import hashlib
import locale
import math
from collections.abc import Callable
from pathlib import Path
from threading import Lock, Thread

import requests

from vcclient.logger import logger

from ...exception import ERROR_CODE_MODULE_NOT_FOUND, VCClientError
from ..data_types.data_types import ModuleInfo, ModuleStatus
from ..data_types.module_manager_data_types import ModuleDownloadStatus
from ..voice_changer_const import ModuleDir

ModuleDownloadCallback = Callable[[ModuleDownloadStatus], None]
ModuleDownloadListCallback = Callable[[list[ModuleDownloadStatus]], None]

# Get system country code
locale.setlocale(locale.LC_ALL, "")
system_locale = locale.getlocale()[0]
if system_locale is None:
    system_locale = "en_US"
system_locale = locale.normalize(system_locale)
try:
    system_locale = system_locale.split(".")[0].split("_")[1].upper()
except Exception:
    system_locale = "US"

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


# Mirror source class
# You can add in .url "Config.BaseURL" and "Config.RemoteIndexURL" to allow remoote file updates.
# "Config.RemoteIndexURL" should include a json which is like this {"contentvec-f.onnx": "modules/contentvec-f.onnx", "rinna_hubert_base-f.onnx": "modules/rinna_hubert_base-f.onnx"} , all paths are relative to "Config.BaseURL" and will be used to update the modules info.
class Source:
    def __init__(self, Name: str, url: dict[str, str], localAsk: str | None = None):
        self.Name = Name
        self.url = url
        self.localAsk = localAsk
        self.RemoteIndex = {"None": "None"}  # This will be filled with the remote index json if available.
        self.AllowedUpdate = False

    Name: str
    url: dict[str, str]
    localAsk: str | None = None
    RemoteIndex: dict[str, str]
    AllowedUpdate: bool


SourceINFO = {
    "Default": Source(
        Name="Default:Global-HuggingFace",
        url={"Default": "Default"},  # This is a placeholder and will not function.
    ),
    "CN": Source(
        Name="Mirror:China-Modelscope@HelloWorldCoder",
        url={
            "Config.RemoteIndexURL": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/index.json?view=false",
            "Config.BaseURL": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/",
            "contentvec-f.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/contentvec/contentvec-f.onnx?view=false",
            "rinna_hubert_base-f.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/rinna_hubert/rinna_hubert_base-f.onnx?view=false",
            "rmvpe_20231006.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/rmvpe/rmvpe_20231006.onnx?view=false",
            "fcpe.onnx": "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/fcpe/fcpe.onnx?view=false",
        },
        localAsk="即将使用HelloWorldCoder维护的托管于Modelscope的镜像下载模块,此镜像不承诺其即时性,且不由官方维护,是否使用?(Y/n) ",
    ),
}


def _get_source_updated_url(id: str) -> str | None:
    if SourceINFO[UseSource].url.get("Config.RemoteIndexURL") and SourceINFO[UseSource].url.get("Config.BaseURL"):
        if SourceINFO[UseSource].RemoteIndex == {"None": "None"}:
            try:
                index_url = SourceINFO[UseSource].url["Config.RemoteIndexURL"]
                base_url = SourceINFO[UseSource].url["Config.BaseURL"]
                response = requests.get(index_url, timeout=(10.0, 60.0))
                response.raise_for_status()
                SourceINFO[UseSource].RemoteIndex = response.json()
            except Exception as e:
                logger.error("Failed to fetch updated URL for module %s from source %s: %s", id, UseSource, e)
        if id in SourceINFO[UseSource].RemoteIndex:
            updated_url = SourceINFO[UseSource].RemoteIndex[id].replace("/../", "/")
            base_url = SourceINFO[UseSource].url["Config.BaseURL"]
            return base_url + updated_url
    return None


UseSource = "Default"

REGISTERED_MODULES: list[ModuleInfo] = [
    ModuleInfo(
        id="contentvec-f.onnx",
        display_name="contentvec-f.onnx",
        urls=[
            "https://huggingface.co/wok000/vcclient_modules/resolve/main/contentvec/contentvec-f.onnx",
            "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/contentvec/contentvec-f.onnx",
        ],
        save_to=ModuleDir / Path("contentvec/contentvec-f.onnx"),
        hash="4b31ed3d95a568fab7952de923ff7f7d3d17128ea6fce69f665509d24c3156db",
    ),
    ModuleInfo(
        id="rinna_hubert_base-f.onnx",
        display_name="rinna_hubert_base-f.onnx",
        urls=[
            "https://huggingface.co/wok000/vcclient_modules/resolve/main/rinna_hubert/rinna_hubert_base-f.onnx",
            "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/rinna_hubert/rinna_hubert_base-f.onnx",
        ],
        save_to=ModuleDir / Path("rinna_hubert/rinna_hubert_base-f.onnx"),
        hash="d00e262757fa1550faac53fa6140dad16ca75603a36ecfead468920a9f744a16",
    ),
    ModuleInfo(
        id="rmvpe_20231006.onnx",
        display_name="rmvpe_20231006.onnx",
        urls=[
            "https://huggingface.co/wok000/vcclient_modules/resolve/main/rmvpe/rmvpe_20231006.onnx",
            "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/rmvpe/rmvpe_20231006.onnx",
        ],
        save_to=ModuleDir / Path("rmvpe/rmvpe_20231006.onnx"),
        hash="84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219",
    ),
    ModuleInfo(
        id="fcpe.onnx",
        display_name="fcpe.onnx",
        urls=[
            "https://huggingface.co/gzivdo/fcpe-onnx/resolve/main/fcpe.onnx",
            "https://www.modelscope.cn/models/HelloWorldCoder/VCC-Forged-RVC-Models/resolve/master/Runtime/fcpe/fcpe.onnx",
        ],
        save_to=ModuleDir / Path("fcpe/fcpe.onnx"),
        hash="b7e4f3871b10641869b7ac5a2d56ed94deb37552c0336d77e17ad6e66760adf0",
    ),
]

RVC_REQUIRED_MODULES = [
    "contentvec-f.onnx",
    "rinna_hubert_base-f.onnx",
    "rmvpe_20231006.onnx",
    "fcpe.onnx",
]

_module_status_list: list[ModuleStatus] = []
_download_threads: dict[str, Thread | None] = {}
_status_initialized: bool = False


def _get_target_module(id: str) -> ModuleInfo:
    for module in REGISTERED_MODULES:
        if module.id == id:
            return copy.copy(module)
    raise VCClientError(ERROR_CODE_MODULE_NOT_FOUND, f"Module {id} is not registered")


def _check_hash(id: str) -> bool:
    target_module = _get_target_module(id)
    with open(target_module.save_to, "rb") as f:
        data = f.read()
        h = hashlib.sha256(data).hexdigest()
        if h != target_module.hash:
            logger.error("hash is not valid: valid:%s, incoming:%s", target_module.hash, h)
            return False
        return True


def get_module_filepath(id: str) -> Path:
    return _get_target_module(id).save_to


def reload_modules() -> None:
    global _module_status_list, _status_initialized
    _module_status_list = []
    for module_info in REGISTERED_MODULES:
        module_status = ModuleStatus(info=module_info, downloaded=False, valid=False)
        if module_info.save_to.exists():
            module_status.downloaded = True
            if _check_hash(module_info.id):
                module_status.valid = True
        _module_status_list.append(module_status)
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
    with requests.get(url, stream=True, allow_redirects=True, timeout=(10.0, 60.0)) as req:
        req.raise_for_status()
        content_length_header = req.headers.get("content-length")
        content_length = int(content_length_header) if content_length_header is not None else 1073741824
        chunk_size = 1048576
        chunk_num = max(1, math.ceil(content_length / chunk_size))
        progress = 0.0
        chunk_index = 0

        with open(target_module.save_to, "wb") as f:
            for chunk in req.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                chunk_index += 1
                progress = min(1, round(chunk_index / chunk_num, 2))
                callback(ModuleDownloadStatus(id=target_module.id, status="processing", progress=progress))

    callback(ModuleDownloadStatus(id=target_module.id, status="validating", progress=progress))

    if not _check_hash(target_module.id):
        target_module.save_to.unlink(missing_ok=True)
        raise RuntimeError(f"Hash validation failed for module: {target_module.id}")


def _download(target_module: ModuleInfo, callback: ModuleDownloadCallback) -> None:
    target_module.save_to.parent.mkdir(parents=True, exist_ok=True)
    urls = [u for u in target_module.urls if u]
    if not urls:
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
    for attempt, url in enumerate(urls):
        if attempt > 0:
            callback(ModuleDownloadStatus(id=target_module.id, status="processing", progress=0))
        try:
            _download_from_url(target_module, url, callback)
            last_error = None
            break
        except Exception as e:
            target_module.save_to.unlink(missing_ok=True)
            last_error = e
            if attempt + 1 < len(urls):
                logger.warning(
                    "Download attempt %d/%d failed for %s from %s (%s); trying next mirror.",
                    attempt + 1,
                    len(urls),
                    target_module.id,
                    url,
                    e,
                )
            else:
                logger.error("Downloading error: %s, %s", target_module.id, e)

    if last_error is not None:
        callback(ModuleDownloadStatus(id=target_module.id, status="error", progress=1, error_message=str(last_error)))
        return

    logger.info("Downloading completed: %s", target_module.id)
    try:
        callback(ModuleDownloadStatus(id=target_module.id, status="done", progress=1))
    except Exception as e:
        logger.error("Failed to send completion callback for %s: %s", target_module.id, e)


def download_module(id: str, callback: ModuleDownloadCallback) -> None:
    logger.info("Downloading module: %s", id)
    target_module = _get_target_module(id)
    has_link = False
    # This will make sure updates will not have to wait for mirrors.
    if (
        (UseSource != "Default")
        and (UseSource in SourceINFO)
        and (id in SourceINFO[UseSource].url)
        and (
            requests.head(SourceINFO[UseSource].url[id], timeout=(10.0, 60.0), allow_redirects=True).status_code == 200
        )
    ):
        target_module.url = SourceINFO[UseSource].url[id]
        has_link = True
    elif UseSource != "Default":
        if SourceINFO[UseSource].AllowedUpdate:
            updated_url = _get_source_updated_url(id)
            if updated_url is not None:
                target_module.url = updated_url
                has_link = True
        else:
            Ask_Perm = input(
                f"We have not found valid a URL for module {id} in the preinstalled index for source {UseSource}. Should we try to fetch a index update from the source? (Y/n) "
            )
            if Ask_Perm.strip().lower() == "n":
                has_link = False
            else:
                SourceINFO[UseSource].AllowedUpdate = True
                updated_url = _get_source_updated_url(id)
                if updated_url is not None:
                    target_module.url = updated_url
                    has_link = True
        if not has_link:
            print(f"Warning: No URL found for module {id} in source {UseSource}. Using default URL.", flush=True)
            print(
                f"Default URL: {target_module.url} , consider downloading the file yourself and save it as {target_module.save_to} if error is shown.",
                flush=True,
            )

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
        if system_locale in SourceINFO:
            print(SourceINFO[system_locale].localAsk, flush=True)
            # This is a security dialog.
            question = input(
                "After checking you country, we think you might have a better download experience using the source "
                + SourceINFO[system_locale].Name
                + ".\nPlease note that this source is  NOT officially maintained. Use it?(Y/n) "
            )
            if question.strip().lower() == "n":
                print("Using default source: " + SourceINFO["Default"].Name, flush=True)
            else:
                global UseSource
                UseSource = system_locale
                print("Using source: " + SourceINFO[UseSource].Name, flush=True)

    def download_callback(status: ModuleDownloadStatus) -> None:
        with lock:
            status_dict[status.id] = status
            callback(list(status_dict.values()))

    for module in rvc_modules:
        download_module(module.info.id, download_callback)

    for threads in _download_threads.values():
        if threads is not None:
            threads.join()
    reload_modules()
