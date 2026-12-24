"""Settings: arguments win over the environment, which wins over the config
file that ``caudals login`` writes."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from ._log import logger

DEFAULT_BASE_URL = "https://api.caudals.com"
ENVIRONMENTS = ("production", "staging", "development")
_FALSE = {"false", "0", "no", "off"}
_TRUE = {"true", "1", "yes", "on"}


def config_path() -> Path:
    """``$CAUDALS_CONFIG``, else ``$XDG_CONFIG_HOME/caudals/config.json``,
    else ``~/.config/caudals/config.json``."""
    explicit = os.environ.get("CAUDALS_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return Path(base) / "caudals" / "config.json"


def read_config_file() -> Dict[str, Any]:
    """The saved settings, or an empty dict. Never raises."""
    path = config_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:  # unreadable or invalid file
        logger.debug("could not read %s: %s", path, exc)
        return {}


def write_config_file(data: Dict[str, Any], path: Optional[Path] = None) -> Path:
    """Write the config file atomically with mode 0600 in a 0700 folder."""
    path = path or config_path()
    folder = path.parent
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(folder, 0o700)
    except OSError:
        pass
    # mkstemp creates the file readable and writable by its owner only (0600)
    fd, tmp = tempfile.mkstemp(prefix=".config-", suffix=".json", dir=str(folder))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.chmod(path, 0o600)
    return path


def delete_config_file() -> bool:
    try:
        config_path().unlink()
        return True
    except FileNotFoundError:
        return False


def parse_bool(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None
    text = value.strip().lower()
    if text in _FALSE:
        return False
    if text in _TRUE:
        return True
    return None


@dataclass
class Settings:
    api_key: Optional[str]
    base_url: str
    agent: Optional[str]
    environment: str
    enabled: bool
    release: Optional[str]
    debug: bool


def resolve_base_url(base_url: Optional[str] = None, file: Optional[Dict[str, Any]] = None) -> str:
    file = read_config_file() if file is None else file
    value = base_url or os.environ.get("CAUDALS_BASE_URL") or file.get("base_url") or DEFAULT_BASE_URL
    return str(value).rstrip("/")


def resolve_api_key(api_key: Optional[str] = None, file: Optional[Dict[str, Any]] = None) -> Optional[str]:
    if api_key:
        return api_key
    env = os.environ.get("CAUDALS_API_KEY")
    if env:
        return env.strip()
    file = read_config_file() if file is None else file
    value = file.get("api_key")
    return str(value) if value else None


def resolve_settings(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    agent: Optional[str] = None,
    environment: Optional[str] = None,
    enabled: Optional[bool] = None,
    release: Optional[str] = None,
    debug: Optional[bool] = None,
) -> Settings:
    file = read_config_file()
    env_enabled = parse_bool(os.environ.get("CAUDALS_ENABLED"))
    if enabled is None:
        enabled = True if env_enabled is None else env_enabled
    environment = environment or os.environ.get("CAUDALS_ENVIRONMENT") or "production"
    if debug is None:
        debug = bool(parse_bool(os.environ.get("CAUDALS_DEBUG")))
    return Settings(
        api_key=resolve_api_key(api_key, file),
        base_url=resolve_base_url(base_url, file),
        agent=agent or os.environ.get("CAUDALS_AGENT") or None,
        environment=environment,
        enabled=bool(enabled),
        release=release or os.environ.get("CAUDALS_RELEASE") or None,
        debug=bool(debug),
    )
