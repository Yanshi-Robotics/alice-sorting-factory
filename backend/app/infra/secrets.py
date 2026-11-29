"""Open-source env & `.api.key/` memory-only API key loader and network proxy resolver.

Resolution order (strictly in memory, never logged or serialized):
1. Process environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `MESHY_API_KEY`)
   — including keys entered via the web UI, which are immediately injected into `os.environ`.
2. Project-local gitignored `.api.key/` directory (`<repo>/.api.key/{openai,gemini,deepseek}.key`, `0700`/`0600`),
   overridable via `ALICE_DOT_KEY_DIR`.
3. Optional legacy gitignored `.env.local` (`temp/local/.env.local` or `<repo>/.env.local`).
4. Optional external read-only dot-key directory specified by `ALICE_KEY_DIR` (or `ALICE_S00_KEY_DIR`).

Security guarantees:
- Zero hardcoded personal or host-specific paths anywhere in this module.
- Plaintext keys are NEVER logged, written into `config/config.yaml`, serialized in HTTP/WS responses, or embedded in errors.
"""
from __future__ import annotations

import os
import socket
import threading
import time
from pathlib import Path
from typing import Literal

_PROXY_CACHE_LOCK = threading.Lock()
_PROXY_CACHE_TTL_S = 300.0
_PREFERRED_PROXY_BY_PROVIDER: dict[str, tuple[str | None, float]] = {}
_WEB_INJECTED_ENV_VARS: set[str] = set()

REPO_ROOT = Path(__file__).resolve().parents[3]
DOT_API_KEY_DIR = REPO_ROOT / ".api.key"
TEMP_ENV_LOCAL_PATH = REPO_ROOT / "temp" / "local" / ".env.local"
DEFAULT_ENV_LOCAL_PATH = REPO_ROOT / ".env.local"

KEY_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "meshy": "MESHY_API_KEY",
}

DOT_KEY_PRIMARY_FILES: dict[str, str] = {
    "openai": "openai.key",
    "gemini": "gemini.key",
    "deepseek": "deepseek.key",
    "meshy": "meshy.key",
}

DOT_KEY_CANDIDATES: dict[str, tuple[str, ...]] = {
    "openai": ("openai.key", ".chatgpt.api.key", ".openai.api.key"),
    "gemini": ("gemini.key", ".gemini.api.key", ".google.api.key"),
    "deepseek": ("deepseek.key", ".deepseek.api.key"),
    "meshy": ("meshy.key", ".meshy.api.key"),
}

KEY_FILES: dict[str, str] = {
    "openai": ".chatgpt.api.key",
    "gemini": ".gemini.api.key",
    "deepseek": ".deepseek.api.key",
    "meshy": ".meshy.api.key",
}

KEY_FILE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "openai": (".chatgpt.api.key", ".openai.api.key"),
    "gemini": (".gemini.api.key", ".google.api.key"),
    "deepseek": (".deepseek.api.key",),
    "meshy": (".meshy.api.key",),
}

WRITABLE_KEY_PROVIDERS: tuple[str, ...] = ("openai", "gemini", "deepseek")

ProxyMode = Literal["auto", "direct", "socks5"]


def _parse_env_file(path: Path) -> dict[str, str]:
    """Read key=value pairs from an optional .env file strictly into a transient dict."""
    if not path.is_file():
        return {}
    result: dict[str, str] = {}
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return {}
    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip()
        if not key:
            continue
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        result[key] = val
    return result


def get_dot_api_key_dir() -> Path | None:
    """Resolve the project-local `.api.key/` directory (isolated automatically under ALICE_ENV_FILE in tests)."""
    explicit = os.environ.get("ALICE_DOT_KEY_DIR")
    if explicit is not None:
        clean = explicit.strip()
        return Path(clean).expanduser() if clean else None
    env_override = os.environ.get("ALICE_ENV_FILE")
    if env_override is not None:
        clean_env = env_override.strip()
        return (Path(clean_env).expanduser().parent / ".api.key") if clean_env else None
    return DOT_API_KEY_DIR


def _resolve_dot_api_key_file(provider: str) -> Path | None:
    dot_dir = get_dot_api_key_dir()
    if dot_dir is None or not dot_dir.is_dir():
        return None
    for fname in DOT_KEY_CANDIDATES[provider]:
        candidate = dot_dir / fname
        if candidate.is_file():
            return candidate
    return None


def _load_dot_api_key_env_values() -> dict[str, str]:
    dot_dir = get_dot_api_key_dir()
    if dot_dir is None or not dot_dir.is_dir():
        return {}
    merged: dict[str, str] = {}
    for env_name in (".env", ".env.local"):
        p = dot_dir / env_name
        if p.is_file():
            merged.update(_parse_env_file(p))
    return merged


def _atomic_write_secret_0600(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(target.parent, 0o700)
    except OSError:
        pass
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, content.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_path, target)


def _load_env_local_values() -> dict[str, str]:
    override = os.environ.get("ALICE_ENV_FILE")
    if override is not None:
        clean = override.strip()
        return _parse_env_file(Path(clean)) if clean else {}
    merged = _parse_env_file(DEFAULT_ENV_LOCAL_PATH)
    merged.update(_parse_env_file(TEMP_ENV_LOCAL_PATH))
    return merged


def _remove_key_from_env_file(path: Path, env_var: str) -> None:
    if not path.is_file():
        return
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return
    kept: list[str] = []
    changed = False
    for raw_line in lines:
        stripped = raw_line.strip()
        candidate = stripped[7:].strip() if stripped.startswith("export ") else stripped
        if stripped and not stripped.startswith("#") and "=" in candidate:
            if candidate.split("=", 1)[0].strip() == env_var:
                changed = True
                continue
        kept.append(raw_line)
    if changed:
        _atomic_write_secret_0600(path, "\n".join(kept).rstrip("\n") + ("\n" if kept else ""))


def save_local_api_keys(
    updates: dict[str, str], *, key_dir: Path | None = None
) -> dict[str, dict[str, object]]:
    """Save API keys into `.api.key/<provider>.key` (0600) AND immediately inject into `os.environ`.

    NEVER touches external `ALICE_KEY_DIR` or `config/config.yaml`, and NEVER returns plaintext.
    """
    target_dir = key_dir or get_dot_api_key_dir() or DOT_API_KEY_DIR
    for provider, raw_val in updates.items():
        if provider not in WRITABLE_KEY_PROVIDERS:
            raise ValueError(f"Provider '{provider}' cannot be modified via web UI")
        clean = (raw_val or "").strip()
        if not clean:
            raise ValueError(f"API key for '{provider}' must not be empty")
        if len(clean) > 512 or any(ch.isspace() or ch == "\x00" for ch in clean):
            raise ValueError(f"API key for '{provider}' contains invalid characters or exceeds limit")

        primary_file = target_dir / DOT_KEY_PRIMARY_FILES[provider]
        _atomic_write_secret_0600(primary_file, clean + "\n")

        env_var = KEY_ENV_VARS[provider]
        os.environ[env_var] = clean
        _WEB_INJECTED_ENV_VARS.add(env_var)

    clear_proxy_cache()
    return check_all_keys_readiness()


def delete_local_api_key(
    provider: str, *, key_dir: Path | None = None
) -> dict[str, dict[str, object]]:
    """Remove a locally saved key from `.api.key/` (and web-injected process env if set via UI)."""
    if provider not in WRITABLE_KEY_PROVIDERS:
        raise ValueError(f"Provider '{provider}' cannot be modified via web UI")
    target_dir = key_dir or get_dot_api_key_dir()
    if target_dir is not None and target_dir.is_dir():
        for fname in DOT_KEY_CANDIDATES[provider]:
            candidate = target_dir / fname
            if candidate.is_file():
                try:
                    candidate.unlink()
                except OSError:
                    pass

    env_var = KEY_ENV_VARS[provider]
    override = os.environ.get("ALICE_ENV_FILE")
    if override and override.strip():
        _remove_key_from_env_file(Path(override.strip()), env_var)
    else:
        _remove_key_from_env_file(TEMP_ENV_LOCAL_PATH, env_var)

    if env_var in _WEB_INJECTED_ENV_VARS:
        os.environ.pop(env_var, None)
        _WEB_INJECTED_ENV_VARS.discard(env_var)

    clear_proxy_cache()
    return check_all_keys_readiness()


def get_key_dir() -> Path | None:
    """Resolve optional external key directory from process env or .env.local (never hardcoded)."""
    for env_name in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR"):
        if env_name in os.environ:
            clean = os.environ.get(env_name, "").strip()
            return Path(clean).expanduser() if clean else None

    env_local = _load_env_local_values()
    for env_name in ("ALICE_KEY_DIR", "ALICE_S00_KEY_DIR"):
        clean = env_local.get(env_name, "").strip()
        if clean:
            return Path(clean).expanduser()
    return None


def _validate_provider(provider: str) -> None:
    if provider not in KEY_ENV_VARS:
        raise ValueError(f"Unsupported key provider: {provider}")


def _resolve_key_file(provider: str) -> Path | None:
    _validate_provider(provider)
    key_dir = get_key_dir()
    if key_dir is None:
        return None
    candidates = KEY_FILE_CANDIDATES[provider]
    for fname in candidates:
        candidate = key_dir / fname
        if candidate.is_file():
            return candidate
    return key_dir / candidates[0]


def key_file_path(provider: str) -> Path | None:
    """Return resolved dot-key path inside ALICE_KEY_DIR when configured, else None."""
    return _resolve_key_file(provider)


def check_key_readiness(provider: str) -> dict[str, object]:
    """Zero-cost readiness check; NEVER returns or logs plaintext secret values."""
    _validate_provider(provider)
    env_var = KEY_ENV_VARS[provider]

    dot_file = _resolve_dot_api_key_file(provider)
    dot_file_ready = False
    dot_file_size = 0
    if dot_file is not None:
        try:
            st = dot_file.stat()
            dot_file_ready = st.st_size > 0
            dot_file_size = st.st_size if dot_file_ready else 0
        except OSError:
            dot_file_ready = False

    dot_env_vals = _load_dot_api_key_env_values()
    dot_env_val = dot_env_vals.get(env_var, "").strip()
    env_local_vals = _load_env_local_values()
    has_local_override = dot_file_ready or bool(dot_env_val) or bool(env_local_vals.get(env_var, "").strip())

    # 1. Process environment variable (includes UI entries immediately injected into os.environ)
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        injected_via_ui = env_var in _WEB_INJECTED_ENV_VARS or dot_file_ready
        return {
            "provider": provider,
            "source": "env_and_dot_key" if injected_via_ui else "env",
            "env_var": env_var,
            "file_name": f".api.key/{DOT_KEY_PRIMARY_FILES[provider]}",
            "ready": True,
            "size_bytes": len(env_val.encode("utf-8")),
            "local_override_present": has_local_override,
            "shadowed_by_env": bool(has_local_override and not injected_via_ui),
        }

    # 2. Project `.api.key/` directory (`<provider>.key` or `.api.key/.env`)
    if dot_file_ready and dot_file is not None:
        return {
            "provider": provider,
            "source": "dot_api_key",
            "env_var": env_var,
            "file_name": f".api.key/{dot_file.name}",
            "ready": True,
            "size_bytes": dot_file_size,
            "local_override_present": True,
            "shadowed_by_env": False,
        }
    if dot_env_val:
        return {
            "provider": provider,
            "source": "dot_api_key",
            "env_var": env_var,
            "file_name": ".api.key/.env",
            "ready": True,
            "size_bytes": len(dot_env_val.encode("utf-8")),
            "local_override_present": True,
            "shadowed_by_env": False,
        }

    # 3. Legacy `.env.local` compatibility
    if env_var not in os.environ:
        local_val = env_local_vals.get(env_var, "").strip()
        if local_val:
            return {
                "provider": provider,
                "source": "env_local",
                "env_var": env_var,
                "file_name": f".api.key/{DOT_KEY_PRIMARY_FILES[provider]}",
                "ready": True,
                "size_bytes": len(local_val.encode("utf-8")),
                "local_override_present": True,
                "shadowed_by_env": False,
            }

    # 4. Optional ALICE_KEY_DIR external read-only dot-key file
    path = _resolve_key_file(provider)
    if path is not None:
        try:
            st = path.stat()
            ready = path.is_file() and st.st_size > 0
            return {
                "provider": provider,
                "source": "key_dir" if ready else "missing",
                "env_var": env_var,
                "file_name": path.name,
                "ready": ready,
                "size_bytes": st.st_size if ready else 0,
                "local_override_present": False,
                "shadowed_by_env": False,
            }
        except OSError:
            pass

    return {
        "provider": provider,
        "source": "missing",
        "env_var": env_var,
        "file_name": f".api.key/{DOT_KEY_PRIMARY_FILES[provider]}",
        "ready": False,
        "size_bytes": 0,
        "local_override_present": False,
        "shadowed_by_env": False,
    }


def check_all_keys_readiness() -> dict[str, dict[str, object]]:
    return {p: check_key_readiness(p) for p in KEY_ENV_VARS}


def load_key_in_memory(provider: str) -> str:
    """Read an API key into memory strictly for an outbound authenticated request."""
    _validate_provider(provider)
    env_var = KEY_ENV_VARS[provider]

    # 1. Explicit process env var
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val

    # 2. Project `.api.key/` directory
    dot_file = _resolve_dot_api_key_file(provider)
    if dot_file is not None:
        val = dot_file.read_text(encoding="utf-8", errors="ignore").strip()
        if val:
            return val
    dot_env_val = _load_dot_api_key_env_values().get(env_var, "").strip()
    if dot_env_val:
        return dot_env_val

    # 3. Optional legacy `.env.local`
    if env_var not in os.environ:
        env_local = _load_env_local_values()
        local_val = env_local.get(env_var, "").strip()
        if local_val:
            return local_val

    # 4. Optional external read-only ALICE_KEY_DIR
    path = _resolve_key_file(provider)
    if path is None or not path.is_file():
        raise FileNotFoundError(
            f"未检测到 {provider} API Key：请在 .api.key/{DOT_KEY_PRIMARY_FILES[provider]} 写入密钥，"
            f"或点击网页「录入 API Key」写入系统环境变量 {env_var}。"
        )
    value = path.read_text(encoding="utf-8").strip()
    if not value:
        raise ValueError(f"密钥文件 {path.name} 为空，请补充有效密钥。")
    return value


def is_tcp_reachable(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def parse_proxy_host_port(proxy_url: str) -> tuple[str, int] | None:
    """Extract (host, port) from a socks5:// or socks5h:// proxy URL."""
    try:
        if "://" not in proxy_url:
            return None
        host_port = proxy_url.split("://", 1)[1].split("/", 1)[0]
        if "@" in host_port:
            host_port = host_port.rsplit("@", 1)[1]
        host, port_s = host_port.rsplit(":", 1)
        port = int(port_s)
        if not host or not (1 <= port <= 65535):
            return None
        return host, port
    except Exception:
        return None


def record_working_proxy(provider: str, proxy: str | None) -> None:
    """Cache the last working proxy (or direct None) per provider to avoid repeated direct-connect timeouts."""
    key = (provider or "").strip().lower()
    if not key:
        return
    with _PROXY_CACHE_LOCK:
        _PREFERRED_PROXY_BY_PROVIDER[key] = (proxy, time.monotonic())


def clear_proxy_cache() -> None:
    with _PROXY_CACHE_LOCK:
        _PREFERRED_PROXY_BY_PROVIDER.clear()


def resolve_proxy_candidates(
    proxy_mode: ProxyMode = "auto",
    socks5_url: str = "socks5://127.0.0.1:1081",
    *,
    provider: str | None = None,
) -> list[str | None]:
    """Return ordered httpx proxy candidates (`None` means direct connection)."""
    if proxy_mode == "direct":
        return [None]
    if proxy_mode == "socks5":
        return [socks5_url]
    candidates: list[str | None] = [None]
    parsed = parse_proxy_host_port(socks5_url)
    socks_up = False
    if parsed is not None:
        host, port = parsed
        if is_tcp_reachable(host, port):
            socks_up = True
            candidates.append(socks5_url)
    if provider:
        key = provider.strip().lower()
        with _PROXY_CACHE_LOCK:
            cached = _PREFERRED_PROXY_BY_PROVIDER.get(key)
        if cached is not None and (time.monotonic() - cached[1]) <= _PROXY_CACHE_TTL_S:
            pref = cached[0]
            if pref in candidates:
                candidates = [pref] + [c for c in candidates if c != pref]
        elif socks_up and key in ("openai", "gemini"):
            candidates = [socks5_url, None]
    return candidates
