"""轻量持久化设置：写到用户配置目录，独立安装/升级后仍然保留。

在某些受限环境里 %APPDATA% 不可写，因此按顺序回退到用户目录、当前目录
和临时目录；正常安装时第一个候选路径即可用。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

APP_DIR_NAME = "IntanRealtimeSorter"
SETTINGS_FILE = "settings.json"


def _candidates() -> list[Path]:
    dirs: list[Path] = []
    appdata = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
    if appdata:
        dirs.append(Path(appdata) / APP_DIR_NAME)
    for base in (Path.home(), Path.cwd(), Path(tempfile.gettempdir())):
        dirs.append(base / ".intan_realtime_sorter")
    result: list[Path] = []
    seen: set[str] = set()
    for directory in dirs:
        path = directory / SETTINGS_FILE
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def settings_path() -> Path:
    """返回第一个可读的已有设置文件；都不存在时返回首选写入路径。"""
    candidates = _candidates()
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def load_settings() -> dict:
    for path in _candidates():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def save_settings(data: dict) -> bool:
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    for path in _candidates():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
            return True
        except OSError:
            continue
    return False


def rhx_endpoint(values: dict) -> dict:
    """Validate saved or explicit endpoints without restoring writable access."""
    from ..io import RHXConnectionConfig

    cfg = RHXConnectionConfig()
    host = values.get("host", cfg.host)
    if not isinstance(host, str) or not host.strip() or any(
        ch.isspace() or ch in "/:\\" or not ch.isprintable() for ch in host.strip()
    ):
        raise ValueError("请输入 RHX 的 IPv4 地址或主机名")
    ports = {
        key: values.get(key, getattr(cfg, key))
        for key in ("command_port", "waveform_port", "spike_port")
    }
    if any(type(port) is not int or not 1 <= port <= 65535 for port in ports.values()):
        raise ValueError("端口必须是 1 到 65535 之间的整数")
    if len(set(ports.values())) != 3:
        raise ValueError("命令、波形和事件需要三个不同的端口")
    return {"host": host.strip(), **ports}
