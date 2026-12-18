from __future__ import annotations

from pathlib import Path

import pytest

from vcclient.voice_changer import voice_changer_const
from vcclient.voice_changer.configuration_manager import configuration_manager as configuration_manager_mod
from vcclient.voice_changer.configuration_manager.configuration_manager import ConfigurationManager


@pytest.fixture(autouse=True)
def _isolate_workspace_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from reading or overwriting the developer's workspace `settings/vc_conf.json`."""
    isolated_conf = tmp_path / "isolated_settings" / "vc_conf.json"
    monkeypatch.setattr(voice_changer_const, "ConfigFile", isolated_conf)
    monkeypatch.setattr(configuration_manager_mod, "ConfigFile", isolated_conf)
    monkeypatch.setattr(ConfigurationManager, "_instance", None)
