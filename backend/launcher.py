"""Standalone remote backend launcher for Colab and Kaggle.

The launcher validates the runtime, downloads the pinned model and llama.cpp
binaries with checksum verification, starts llama-server on loopback, opens a
public tunnel, runs a hard self-test over the public URL and only then prints
the versioned connection code.  It contains no secrets in logs or errors.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Callable, Iterable
from typing import Any, TextIO
from urllib.parse import quote, urlsplit

import httpx

BACKEND_VERSION = "1.0.0"
MODEL_ALIAS = "deepseek-v4-uncensored"
HF_REPO = "pengsonal/DeepSeek-V4-All-Devices-GGUF"
HF_REVISION = "c9c3133638a9828115a8d02c203587867bc7a608"
LLAMA_RELEASE = "b13368"
LLAMA_PORT = 8080
LLAMA_BIND_HOST = "127.0.0.1"
MIN_CONTEXT_TOKENS = 16384
MAX_CONTEXT_TOKENS = 65536
ALLOWED_TUNNELS = frozenset({"cloudflare", "ngrok"})


@dataclass(frozen=True)
class Profile:
    key: str
    filename: str
    min_vram_gb: int


PROFILES = {
    "9b-q4": Profile(
        key="9b-q4",
        filename="DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf",
        min_vram_gb=12,
    ),
    "4b-q4": Profile(
        key="4b-q4",
        filename="DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf",
        min_vram_gb=6,
    ),
}


@dataclass(frozen=True)
class DownloadAsset:
    name: str
    url: str
    sha256: str
    filename: str


LLAMA_ASSETS = (
    DownloadAsset(
        name="llama.cpp CUDA-12.8-Binary",
        url="https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
        sha256="ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82",
        filename="llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ),
    DownloadAsset(
        name="llama.cpp CUDA-12.8-Runtime",
        url="https://github.com/ggml-org/llama.cpp/releases/download/b13368/cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
        sha256="c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22",
        filename="cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ),
)

CLOUDFLARED_VERSION = "2026.12.2"
CLOUDFLARED_ASSET = DownloadAsset(
    name="cloudflared",
    url="https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-linux-amd64",
    sha256="758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2",
    filename="cloudflared-linux-amd64",
)

NGROK_VERSION = "3.39.17"
NGROK_ASSET = DownloadAsset(
    name="ngrok",
    url="https://bin.equinox.io/a/6P88WK5Fi22/ngrok-v3-3.39.17-linux-amd64.tar.gz",
    sha256="dd09de717b3305fdec16d7a4595bc51cb374e7bc0bc1e89f4e8837ecfb9ab308",
    filename="ngrok-v3-3.39.17-linux-amd64.tar.gz",
)

_CF_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
_NGROK_URL_RE = re.compile(
    r"https://[a-zA-Z0-9][a-zA-Z0-9.-]*\.ngrok(?:-free)?\.(?:app|io|dev)"
)
_NGROK_HOST_RE = re.compile(
    r"(?:^|\.)ngrok(?:-free)?\.(?:app|io|dev)$", re.IGNORECASE
)
_OOM_PATTERNS = (
    "out of memory",
    "outofmemory",
    "cuda error",
    "cudamalloc",
    "failed to allocate",
    "alloc failed",
    "insufficient memory",
)


class LauncherError(RuntimeError):
    pass


class PreflightError(LauncherError):
    pass


class DownloadError(LauncherError):
    pass


class TunnelError(LauncherError):
    pass


class SelfTestError(LauncherError):
    pass


@dataclass(frozen=True)
class HfFileInfo:
    size: int
    sha256: str


def validate_profile(profile: str) -> Profile:
    if profile not in PROFILES:
        raise LauncherError(
            f"Unbekanntes Profil '{profile}'. Erlaubt sind: {', '.join(sorted(PROFILES))}."
        )
    return PROFILES[profile]


def validate_context_tokens(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LauncherError("CONTEXT_TOKENS muss eine ganze Zahl sein.")
    if value < MIN_CONTEXT_TOKENS or value > MAX_CONTEXT_TOKENS:
        raise LauncherError(
            f"CONTEXT_TOKENS muss zwischen {MIN_CONTEXT_TOKENS} und {MAX_CONTEXT_TOKENS} liegen."
        )
    return value


def validate_tunnel(tunnel: str) -> str:
    if tunnel not in ALLOWED_TUNNELS:
        raise LauncherError("Unbekannter Tunnel. Erlaubt sind 'cloudflare' und 'ngrok'.")
    return tunnel


def default_work_dir() -> Path:
    env_dir = os.environ.get("BACKEND_WORKDIR")
    if env_dir:
        return Path(env_dir)
    if Path("/content").is_dir():
        return Path("/content/uncensored-deepseek-backend")
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/uncensored-deepseek-backend")
    return Path(tempfile.gettempdir()) / "uncensored-deepseek-backend"


def parse_vram_mib(output: str) -> list[int]:
    values: list[int] = []
    for line in output.splitlines():
        match = re.search(r"(\d+)", line)
        if match:
            values.append(int(match.group(1)))
    return values


def detect_gpu_vram_mib(
    runner: Callable[..., Any] = subprocess.run,
) -> list[int]:
    try:
        result = runner(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except FileNotFoundError as exc:
        raise PreflightError(
            "nvidia-smi wurde nicht gefunden. Es ist keine CUDA-GPU verfügbar. "
            "Colab: Laufzeit → GPU-Runtime wählen. Kaggle: GPU-Accelerator aktivieren."
        ) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise PreflightError(
            "Die GPU konnte nicht geprüft werden. Bitte GPU-Runtime in Colab/Kaggle aktivieren."
        ) from exc
    if getattr(result, "returncode", 1) != 0:
        raise PreflightError(
            "Keine CUDA-GPU erkannt. Colab: Laufzeit → GPU-Runtime wählen. "
            "Kaggle: GPU-Accelerator aktivieren."
        )
    values = parse_vram_mib(getattr(result, "stdout", "") or "")
    if not values:
        raise PreflightError(
            "Keine CUDA-GPU erkannt. Colab: Laufzeit → GPU-Runtime wählen. "
            "Kaggle: GPU-Accelerator aktivieren."
        )
    return values


def preflight_gpu(
    profile: str,
    runner: Callable[..., Any] = subprocess.run,
) -> int:
    profile_info = validate_profile(profile)
    values = detect_gpu_vram_mib(runner)
    available_mib = max(values)
    required_mib = profile_info.min_vram_gb * 1024
    if available_mib < required_mib:
        available_gb = available_mib / 1024
        recommendation = (
            ' Bitte PROFILE = "4b-q4" (4B-Modell) wählen.'
            if profile == "9b-q4"
            else ""
        )
        raise PreflightError(
            f"Zu wenig VRAM für Profil {profile}: {available_gb:.1f} GB verfügbar, "
            f"mindestens {profile_info.min_vram_gb} GB benötigt.{recommendation}"
        )
    return available_mib


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
) -> bool:
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if expected_sha256 is not None:
        return sha256_file(path).lower() == expected_sha256.lower()
    return True


def download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    retries: int = 4,
    timeout: float = 60.0,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    retry_delay: float = 1.0,
) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verify_file(dest, expected_sha256=expected_sha256, expected_size=expected_size):
        return dest
    if dest.exists():
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    last_error = "unbekannter Fehler"
    attempts = max(1, retries)
    for attempt in range(attempts):
        existing_size = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={existing_size}-"} if existing_size > 0 else {}
        try:
            with httpx.Client(
                timeout=timeout,
                transport=transport,
                follow_redirects=True,
            ) as client:
                with client.stream("GET", url, headers=headers) as response:
                    if response.status_code == 416 and existing_size > 0:
                        try:
                            part.unlink()
                        except OSError:
                            pass
                        last_error = "HTTP 416"
                        continue
                    if response.status_code not in (200, 206):
                        last_error = f"HTTP {response.status_code}"
                        if response.status_code < 500 and response.status_code != 429:
                            break
                        if attempt + 1 < attempts:
                            sleep(retry_delay)
                        continue
                    mode = "ab" if response.status_code == 206 and existing_size > 0 else "wb"
                    with part.open(mode) as handle:
                        for chunk in response.iter_bytes():
                            if chunk:
                                handle.write(chunk)
        except (httpx.HTTPError, OSError) as exc:
            last_error = type(exc).__name__
            if attempt + 1 < attempts:
                sleep(retry_delay)
            continue
        if not verify_file(part, expected_sha256=expected_sha256, expected_size=expected_size):
            last_error = "Prüfsumme oder Größe stimmt nicht"
            try:
                part.unlink()
            except OSError:
                pass
            if attempt + 1 < attempts:
                sleep(retry_delay)
            continue
        part.replace(dest)
        return dest
    raise DownloadError(f"Download fehlgeschlagen ({last_error}): {dest.name}")


def extract_archive(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    names = archive.name.lower()
    if names.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive, "r:*") as tar:
            for member in tar.getmembers():
                target = (dest / member.name).resolve()
                if dest.resolve() not in target.parents and target != dest.resolve():
                    raise DownloadError("Archiv enthält einen unsicheren Pfad.")
            try:
                tar.extractall(dest, filter="data")
            except TypeError:  # pragma: no cover - older Python
                tar.extractall(dest)
        return
    if names.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                target = (dest / name).resolve()
                if dest.resolve() not in target.parents and target != dest.resolve():
                    raise DownloadError("Archiv enthält einen unsicheren Pfad.")
            zf.extractall(dest)
        return
    raise DownloadError(f"Nicht unterstütztes Archivformat: {archive.name}")


def find_binary(root: Path, name: str) -> Path | None:
    if not root.exists():
        return None
    candidates = sorted(
        path for path in root.rglob(name) if path.is_file() and path.name == name
    )
    return candidates[0] if candidates else None


def collect_library_dirs(root: Path) -> list[Path]:
    dirs: set[Path] = set()
    if not root.exists():
        return []
    for path in root.rglob("*"):
        if path.is_file() and (path.name.endswith(".so") or ".so." in path.name):
            dirs.add(path.parent)
    return sorted(dirs)


def build_library_env(root: Path, binary: Path) -> dict[str, str]:
    lib_dirs = collect_library_dirs(root)
    paths = [str(binary.parent)] + [str(p) for p in lib_dirs if p != binary.parent]
    existing = os.environ.get("LD_LIBRARY_PATH")
    if existing:
        paths.append(existing)
    return {"LD_LIBRARY_PATH": os.pathsep.join(paths)}


def extract_hf_file_metadata(payload: Any, filename: str) -> HfFileInfo:
    if not isinstance(payload, list):
        raise LauncherError(
            "Hugging-Face-Metadaten konnten nicht gelesen werden. Läuft die Sitzung mit Internet?"
        )
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path")
        if not isinstance(path, str):
            continue
        if path == filename or Path(path).name == filename:
            lfs = entry.get("lfs")
            if not isinstance(lfs, dict):
                break
            oid = lfs.get("oid")
            size = lfs.get("size", entry.get("size"))
            if isinstance(oid, str) and isinstance(size, int):
                return HfFileInfo(size=size, sha256=oid)
            break
    raise LauncherError(
        f"Die Datei '{filename}' wurde in der gepinnten Hugging-Face-Revision nicht gefunden."
    )


def fetch_hf_file_metadata(
    filename: str,
    *,
    transport: httpx.BaseTransport | None = None,
    repo: str = HF_REPO,
    revision: str = HF_REVISION,
) -> HfFileInfo:
    url = f"https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
    try:
        with httpx.Client(timeout=30.0, transport=transport, follow_redirects=True) as client:
            response = client.get(url)
    except httpx.HTTPError as exc:
        raise LauncherError(
            "Hugging-Face-Metadaten konnten nicht geladen werden. Läuft die Sitzung mit Internet?"
        ) from exc
    if response.status_code != 200:
        raise LauncherError(
            f"Hugging-Face-Metadaten lieferten HTTP {response.status_code}."
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise LauncherError("Hugging-Face-Metadaten sind ungültig.") from exc
    return extract_hf_file_metadata(payload, filename)


def build_hf_file_url(filename: str) -> str:
    quoted = quote(filename)
    return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{quoted}?download=true"


def ensure_gguf(
    profile: str,
    work_dir: Path,
    *,
    transport: httpx.BaseTransport | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    info = validate_profile(profile)
    log(f"Lade Modellmetadaten für {info.filename} ...")
    metadata = fetch_hf_file_metadata(info.filename, transport=transport)
    dest = work_dir / "models" / info.filename
    log(f"Lade Modell {info.filename} ({metadata.size / (1024**3):.2f} GB) ...")
    download_file(
        build_hf_file_url(info.filename),
        dest,
        expected_sha256=metadata.sha256,
        expected_size=metadata.size,
        retries=5,
        timeout=120.0,
        transport=transport,
    )
    return dest


def ensure_llama_runtime(
    work_dir: Path,
    *,
    transport: httpx.BaseTransport | None = None,
    log: Callable[[str], None] = print,
) -> tuple[Path, dict[str, str]]:
    downloads = work_dir / "downloads"
    archives: list[Path] = []
    for asset in LLAMA_ASSETS:
        log(f"Lade {asset.name} ...")
        archives.append(
            download_file(
                asset.url,
                downloads / asset.filename,
                expected_sha256=asset.sha256,
                timeout=120.0,
                transport=transport,
            )
        )
    target = work_dir / "llama"
    marker = target / ".extracted.json"
    marker_payload = {asset.filename: asset.sha256 for asset in LLAMA_ASSETS}
    binary = find_binary(target, "llama-server")
    marker_ok = False
    if marker.exists() and binary is not None:
        try:
            marker_ok = json.loads(marker.read_text(encoding="utf-8")) == marker_payload
        except (OSError, ValueError):
            marker_ok = False
    if not marker_ok:
        for archive in archives:
            extract_archive(archive, target)
        marker.write_text(json.dumps(marker_payload), encoding="utf-8")
    binary = find_binary(target, "llama-server")
    if binary is None:
        raise LauncherError("llama-server wurde im gepinnten llama.cpp-Archiv nicht gefunden.")
    os.chmod(binary, 0o755)
    return binary, build_library_env(target, binary)


def ensure_cloudflared(
    work_dir: Path,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    dest = work_dir / "bin" / "cloudflared"
    download_file(
        CLOUDFLARED_ASSET.url,
        dest,
        expected_sha256=CLOUDFLARED_ASSET.sha256,
        timeout=120.0,
        transport=transport,
    )
    os.chmod(dest, 0o755)
    return dest


def ensure_ngrok(
    work_dir: Path,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    downloads = work_dir / "downloads"
    archive = download_file(
        NGROK_ASSET.url,
        downloads / NGROK_ASSET.filename,
        expected_sha256=NGROK_ASSET.sha256,
        timeout=120.0,
        transport=transport,
    )
    target = work_dir / "ngrok"
    binary = find_binary(target, "ngrok")
    if binary is None:
        extract_archive(archive, target)
        binary = find_binary(target, "ngrok")
    if binary is None:
        raise LauncherError("ngrok-Binary wurde im Archiv nicht gefunden.")
    os.chmod(binary, 0o755)
    return binary


def read_ngrok_token() -> str | None:
    for name in ("NGROK_AUTHTOKEN", "NGROK_AUTH_TOKEN"):
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    try:  # pragma: no cover - only available in Colab
        from google.colab import userdata  # type: ignore

        value = userdata.get("NGROK_AUTHTOKEN")
        if value and str(value).strip():
            return str(value).strip()
    except Exception:
        pass
    try:  # pragma: no cover - only available in Kaggle
        from kaggle_secrets import UserSecretsClient  # type: ignore

        value = UserSecretsClient().get_secret("NGROK_AUTHTOKEN")
        if value and str(value).strip():
            return str(value).strip()
    except Exception:
        pass
    return None


def extract_cloudflare_url(text: str) -> str | None:
    match = _CF_URL_RE.search(text)
    if match:
        return match.group(0)
    return None


def _walk_json_urls(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"url", "public_url"} and isinstance(item, str):
                yield item
            yield from _walk_json_urls(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_json_urls(item)


def extract_ngrok_url(text: str) -> str | None:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        for url in _walk_json_urls(payload):
            parts = urlsplit(url)
            if parts.scheme == "https" and parts.hostname and _NGROK_HOST_RE.search(parts.hostname):
                return url
    match = _NGROK_URL_RE.search(text)
    if match:
        return match.group(0)
    return None


def extract_tunnel_url(text: str, tunnel: str) -> str | None:
    if tunnel == "cloudflare":
        return extract_cloudflare_url(text)
    if tunnel == "ngrok":
        return extract_ngrok_url(text)
    return None


def sanitize_log(text: str, secrets_to_hide: Iterable[str] = ()) -> str:
    sanitized = text
    for secret in secrets_to_hide:
        if secret:
            sanitized = sanitized.replace(secret, "[entfernt]")
    sanitized = re.sub(
        r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1[entfernt]", sanitized
    )
    return sanitized


def tail_log(path: Path, max_chars: int = 4000) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) <= max_chars:
        return text
    return "... (gekürzt) ...\n" + text[-max_chars:]


def wait_for_tunnel_url(
    process: subprocess.Popen[Any],
    log_path: Path,
    tunnel: str,
    *,
    timeout: float = 90.0,
    poll_interval: float = 0.5,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        text = tail_log(log_path, max_chars=200_000)
        url = extract_tunnel_url(text, tunnel)
        if url:
            return url
        if process.poll() is not None:
            raise TunnelError(
                f"Der {tunnel}-Tunnel wurde vorzeitig beendet (Exit-Code {process.returncode})."
            )
        sleep(poll_interval)
    raise TunnelError(
        f"Die öffentliche Tunnel-URL konnte nicht innerhalb von {int(timeout)} Sekunden ermittelt werden."
    )


def build_llama_command(
    binary: Path, gguf_path: Path, context_tokens: int
) -> list[str]:
    return [
        str(binary),
        "-m",
        str(gguf_path),
        "--alias",
        MODEL_ALIAS,
        "--host",
        LLAMA_BIND_HOST,
        "--port",
        str(LLAMA_PORT),
        "--ctx-size",
        str(context_tokens),
        "--parallel",
        "1",
        "-ngl",
        "99",
        "--jinja",
        "--no-webui",
        "--cors-origins",
        "localhost",
        "--reasoning-format",
        "deepseek",
        "--sse-ping-interval",
        "15",
    ]


def _start_logged_process(
    command: list[str],
    log_path: Path,
    env: dict[str, str] | None = None,
) -> subprocess.Popen[Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("wb")
    try:
        return subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    finally:
        handle.close()


def terminate_process(process: subprocess.Popen[Any] | None, timeout: float = 5.0) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        else:  # pragma: no cover - Windows
            process.terminate()
    except OSError:
        try:
            process.terminate()
        except OSError:
            return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            else:  # pragma: no cover - Windows
                process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def llama_startup_hint(log_text: str, profile: str) -> str:
    lowered = log_text.lower()
    if any(pattern in lowered for pattern in _OOM_PATTERNS):
        if profile == "9b-q4":
            return 'Vermutlich zu wenig VRAM/RAM. Bitte PROFILE = "4b-q4" (4B-Modell) wählen.'
        return "Vermutlich zu wenig VRAM/RAM. Bitte kleinere Kontextgröße testen oder andere GPU-Runtime wählen."
    if profile == "9b-q4":
        return 'Prüfe die Logs. Bei Speicherproblemen PROFILE = "4b-q4" (4B-Modell) wählen.'
    return "Prüfe die Logs und starte die Sitzung mit GPU-Runtime erneut."


def wait_for_llama_ready(
    process: subprocess.Popen[Any],
    *,
    api_key: str,
    log_path: Path,
    profile: str,
    base_url: str = f"http://{LLAMA_BIND_HOST}:{LLAMA_PORT}",
    timeout: float = 180.0,
    poll_interval: float = 0.5,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    deadline = monotonic() + timeout
    headers = {"Authorization": f"Bearer {api_key}"}
    while monotonic() < deadline:
        if process.poll() is not None:
            log_text = tail_log(log_path)
            raise LauncherError(
                "llama-server wurde während des Starts beendet. "
                + llama_startup_hint(log_text, profile)
            )
        try:
            with httpx.Client(timeout=2.0, trust_env=False) as client:
                response = client.get(f"{base_url}/v1/models", headers=headers)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        sleep(poll_interval)
    raise LauncherError(
        "llama-server wurde nicht rechtzeitig bereit. "
        + llama_startup_hint(tail_log(log_path), profile)
    )


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"}


def _extract_message_text(message: dict[str, Any]) -> str:
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str):
        parts.append(reasoning)
    return "".join(parts).strip()


def run_self_test(
    public_url: str,
    api_key: str,
    *,
    transport: httpx.BaseTransport | None = None,
    timeout: float = 180.0,
    log: Callable[[str], None] = print,
) -> None:
    base = public_url.rstrip("/")
    headers = _auth_headers(api_key)
    with httpx.Client(timeout=httpx.Timeout(connect=20.0, read=timeout, write=30.0, pool=20.0), transport=transport, follow_redirects=True) as client:
        log("Selbsttest 1/4: /v1/models ...")
        try:
            response = client.get(f"{base}/v1/models", headers=headers, timeout=30.0)
        except httpx.HTTPError as exc:
            raise SelfTestError("Selbsttest /v1/models: Tunnel nicht erreichbar.") from exc
        if response.status_code != 200:
            raise SelfTestError(
                f"Selbsttest /v1/models fehlgeschlagen (HTTP {response.status_code})."
            )
        try:
            models_payload = response.json()
        except ValueError as exc:
            raise SelfTestError("Selbsttest /v1/models lieferte kein JSON.") from exc
        data = models_payload.get("data") if isinstance(models_payload, dict) else None
        model_ids = {
            entry.get("id")
            for entry in data or []
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }
        if MODEL_ALIAS not in model_ids:
            raise SelfTestError(
                f"Selbsttest /v1/models: Modell-Alias '{MODEL_ALIAS}' fehlt."
            )

        log("Selbsttest 2/4: Nicht-streamende Chat Completion ...")
        try:
            response = client.post(
                f"{base}/v1/chat/completions",
                headers=headers,
                json={
                    "model": MODEL_ALIAS,
                    "messages": [{"role": "user", "content": "Antworte mit genau: OK"}],
                    "stream": False,
                    "max_tokens": 32,
                    "temperature": 0,
                },
            )
        except httpx.HTTPError as exc:
            raise SelfTestError("Selbsttest Chat Completion: Backend nicht erreichbar.") from exc
        if response.status_code != 200:
            raise SelfTestError(
                f"Selbsttest Chat Completion fehlgeschlagen (HTTP {response.status_code})."
            )
        try:
            chat_payload = response.json()
        except ValueError as exc:
            raise SelfTestError("Selbsttest Chat Completion lieferte kein JSON.") from exc
        choices = chat_payload.get("choices") if isinstance(chat_payload, dict) else None
        if not isinstance(choices, list) or not choices:
            raise SelfTestError("Selbsttest Chat Completion lieferte keine Antwort.")
        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        message = first_choice.get("message") if isinstance(first_choice.get("message"), dict) else {}
        if not _extract_message_text(message):
            raise SelfTestError("Selbsttest Chat Completion lieferte eine leere Antwort.")

        log("Selbsttest 3/4: Streamende Chat Completion ...")
        saw_delta = False
        saw_done = False
        try:
            with client.stream(
                "POST",
                f"{base}/v1/chat/completions",
                headers=headers,
                json={
                    "model": MODEL_ALIAS,
                    "messages": [{"role": "user", "content": "Sag kurz Hallo."}],
                    "stream": True,
                    "max_tokens": 16,
                    "temperature": 0,
                },
            ) as stream_response:
                if stream_response.status_code != 200:
                    raise SelfTestError(
                        f"Selbsttest Streaming fehlgeschlagen (HTTP {stream_response.status_code})."
                    )
                for line in stream_response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_text = line[5:].strip()
                    if data_text == "[DONE]":
                        saw_done = True
                        continue
                    if not data_text:
                        continue
                    try:
                        chunk = json.loads(data_text)
                    except ValueError:
                        continue
                    if isinstance(chunk, dict) and chunk.get("choices"):
                        saw_delta = True
        except httpx.HTTPError as exc:
            raise SelfTestError("Selbsttest Streaming: Backend nicht erreichbar.") from exc
        if not saw_delta:
            raise SelfTestError("Selbsttest Streaming lieferte keine SSE-Deltas.")
        if not saw_done:
            raise SelfTestError("Selbsttest Streaming lieferte kein [DONE].")

        log("Selbsttest 4/4: Tool-Call ...")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Liefert die aktuelle Temperatur für eine Stadt.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "Stadtname"},
                            "temperature": {
                                "type": "number",
                                "description": "Temperatur in Grad Celsius",
                            },
                        },
                        "required": ["city", "temperature"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
        tool_error = "kein strukturierter get_weather-Tool-Call"
        for attempt in range(1, 3):
            messages = [
                {
                    "role": "system",
                    "content": "Du bist ein Assistent. Nutze bei Wetterfragen das Tool get_weather.",
                },
                {
                    "role": "user",
                    "content": "Wie ist das Wetter in Berlin? Nutze get_weather mit Temperatur 0.",
                },
            ]
            if attempt == 2:
                messages.append(
                    {
                        "role": "system",
                        "content": "Rufe jetzt zwingend das Tool get_weather mit city=Berlin und temperature=0 auf.",
                    }
                )
            try:
                response = client.post(
                    f"{base}/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": MODEL_ALIAS,
                        "messages": messages,
                        "tools": tools,
                        "tool_choice": {
                            "type": "function",
                            "function": {"name": "get_weather"},
                        },
                        "stream": False,
                        "max_tokens": 512,
                        "temperature": 0,
                    },
                )
            except httpx.HTTPError:
                tool_error = "Backend nicht erreichbar"
                continue
            if response.status_code != 200:
                tool_error = f"HTTP {response.status_code}"
                continue
            try:
                payload = response.json()
            except ValueError:
                tool_error = "ungültiges JSON"
                continue
            choices = payload.get("choices") if isinstance(payload, dict) else None
            if not isinstance(choices, list) or not choices:
                tool_error = "leere Antwort"
                continue
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
            if not isinstance(tool_calls, list) or not tool_calls:
                tool_error = "kein tool_calls-Eintrag"
                continue
            found = False
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                function = call.get("function")
                if not isinstance(function, dict) or function.get("name") != "get_weather":
                    continue
                arguments = function.get("arguments")
                try:
                    parsed_arguments = json.loads(arguments) if isinstance(arguments, str) else None
                except ValueError:
                    parsed_arguments = None
                if isinstance(parsed_arguments, dict):
                    found = True
                    break
                tool_error = "get_weather-Argumente sind kein gültiges JSON-Objekt"
            if found:
                tool_error = ""
                break
            if tool_error == "kein tool_calls-Eintrag":
                tool_error = "kein get_weather-Tool-Call"
        if tool_error:
            raise SelfTestError(
                "Tool-Call-Selbsttest fehlgeschlagen: "
                + tool_error
                + ". Chat-Template und Tool-Parser in der Serverkonfiguration prüfen; "
                "der Test wird nicht umgangen."
            )
        log("Selbsttest erfolgreich.")


def build_connection_code(
    public_url: str,
    api_key: str,
    profile: str,
    context_tokens: int,
    tunnel: str,
    *,
    issued_at: str | None = None,
) -> str:
    validate_profile(profile)
    validate_context_tokens(context_tokens)
    validate_tunnel(tunnel)
    parts = urlsplit(public_url)
    if parts.scheme != "https" or not parts.hostname:
        raise LauncherError("Die öffentliche Tunnel-URL muss eine gültige https-URL sein.")
    if issued_at is None:
        issued_at = (
            datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
    payload = {
        "v": 1,
        "url": public_url.rstrip("/"),
        "api_key": api_key,
        "model": MODEL_ALIAS,
        "profile": profile,
        "context": context_tokens,
        "tunnel": tunnel,
        "issued_at": issued_at,
    }
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    token = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return "dsv4://v1." + token


def _print_log_tail(
    label: str,
    path: Path | None,
    *,
    stderr: TextIO,
    secrets_to_hide: Iterable[str],
) -> None:
    if path is None:
        return
    text = tail_log(path)
    if not text.strip():
        return
    print(f"\n--- {label} (gekürzt) ---", file=stderr)
    print(sanitize_log(text, secrets_to_hide), file=stderr)


def run_backend(
    profile: str,
    tunnel: str,
    context_tokens: int,
    *,
    work_dir: Path | None = None,
    ngrok_token: str | None = None,
    transport: httpx.BaseTransport | None = None,
    gpu_runner: Callable[..., Any] = subprocess.run,
    stdout: TextIO = sys.stdout,
    stderr: TextIO = sys.stderr,
) -> int:
    def out(message: str) -> None:
        print(message, file=stdout, flush=True)

    validate_profile(profile)
    validate_tunnel(tunnel)
    validate_context_tokens(context_tokens)
    target_dir = Path(work_dir) if work_dir is not None else default_work_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    logs = target_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    processes: list[subprocess.Popen[Any]] = []
    secrets_to_hide: list[str] = []
    llama_log: Path | None = None
    tunnel_log: Path | None = None

    try:
        out("1/6 GPU-Runtime prüfen ...")
        vram_mib = preflight_gpu(profile, runner=gpu_runner)
        out(f"GPU erkannt: {vram_mib / 1024:.1f} GB VRAM.")

        out("2/6 Modell vorbereiten ...")
        gguf = ensure_gguf(profile, target_dir, transport=transport, log=out)

        out("3/6 llama.cpp und CUDA-Runtime vorbereiten ...")
        llama_binary, library_env = ensure_llama_runtime(
            target_dir, transport=transport, log=out
        )

        llama_api_key = secrets.token_urlsafe(32)
        secrets_to_hide.append(llama_api_key)
        llama_log = logs / "llama-server.log"
        llama_env = os.environ.copy()
        llama_env.update(library_env)
        llama_env["LLAMA_API_KEY"] = llama_api_key
        command = build_llama_command(llama_binary, gguf, context_tokens)
        out("4/6 llama-server starten ...")
        llama_process = _start_logged_process(command, llama_log, env=llama_env)
        processes.append(llama_process)
        wait_for_llama_ready(
            llama_process,
            api_key=llama_api_key,
            log_path=llama_log,
            profile=profile,
        )

        if tunnel == "ngrok":
            token = ngrok_token or read_ngrok_token()
            if not token:
                raise TunnelError(
                    "NGROK_AUTHTOKEN fehlt. In Colab/Kaggle als Secret oder als "
                    "Umgebungsvariable NGROK_AUTHTOKEN setzen."
                )
            secrets_to_hide.append(token)
            out("5/6 ngrok-Tunnel starten ...")
            tunnel_binary = ensure_ngrok(target_dir, transport=transport)
            tunnel_log = logs / "ngrok.log"
            tunnel_env = os.environ.copy()
            tunnel_env["NGROK_AUTHTOKEN"] = token
            tunnel_command = [
                str(tunnel_binary),
                "http",
                f"http://{LLAMA_BIND_HOST}:{LLAMA_PORT}",
                "--log",
                "stdout",
                "--log-format",
                "json",
            ]
            tunnel_process = _start_logged_process(
                tunnel_command, tunnel_log, env=tunnel_env
            )
        else:
            out("5/6 Cloudflare-Quick-Tunnel starten ...")
            tunnel_binary = ensure_cloudflared(target_dir, transport=transport)
            tunnel_log = logs / "cloudflared.log"
            tunnel_command = [
                str(tunnel_binary),
                "tunnel",
                "--url",
                f"http://{LLAMA_BIND_HOST}:{LLAMA_PORT}",
                "--no-autoupdate",
            ]
            tunnel_process = _start_logged_process(tunnel_command, tunnel_log)
        processes.append(tunnel_process)
        public_url = wait_for_tunnel_url(tunnel_process, tunnel_log, tunnel)
        out(f"Tunnel bereit: {public_url}")

        out("6/6 Selbsttest über die öffentliche Tunnel-URL ...")
        run_self_test(public_url, llama_api_key, transport=transport, log=out)

        connection_code = build_connection_code(
            public_url, llama_api_key, profile, context_tokens, tunnel
        )
        out("")
        out("Backend ist bereit.")
        out("Verbindungscode (wie ein Passwort behandeln, nicht teilen):")
        out("")
        out(connection_code)
        out("")
        out("Die Sitzung bleibt aktiv, solange dieses Notebook läuft. Abbruch mit Stop/Interrupt.")
        while True:
            if llama_process.poll() is not None:
                raise LauncherError(
                    "llama-server wurde beendet. "
                    + llama_startup_hint(tail_log(llama_log), profile)
                )
            if tunnel_process.poll() is not None:
                raise TunnelError(
                    f"Der {tunnel}-Tunnel wurde beendet (Exit-Code {tunnel_process.returncode}). "
                    "Bitte das Notebook neu starten."
                )
            time.sleep(1.0)
    except KeyboardInterrupt:
        out("\nBackend wird beendet.")
        return 0
    except LauncherError as exc:
        print(f"\nFehler: {sanitize_log(str(exc), secrets_to_hide)}", file=stderr)
        _print_log_tail(
            "llama-server-Log", llama_log, stderr=stderr, secrets_to_hide=secrets_to_hide
        )
        _print_log_tail(
            "Tunnel-Log", tunnel_log, stderr=stderr, secrets_to_hide=secrets_to_hide
        )
        print(
            "Nächster Schritt: GPU-Runtime und Internet prüfen, Notebook neu starten "
            'oder bei Speicherproblemen PROFILE = "4b-q4" wählen.',
            file=stderr,
        )
        return 1
    except Exception as exc:
        print(
            f"\nUnerwarteter Fehler: {sanitize_log(type(exc).__name__, secrets_to_hide)}",
            file=stderr,
        )
        _print_log_tail(
            "llama-server-Log", llama_log, stderr=stderr, secrets_to_hide=secrets_to_hide
        )
        _print_log_tail(
            "Tunnel-Log", tunnel_log, stderr=stderr, secrets_to_hide=secrets_to_hide
        )
        print(
            "Nächster Schritt: Notebook neu starten und die Ausgabe prüfen. "
            'Bei Speicherproblemen PROFILE = "4b-q4" wählen.',
            file=stderr,
        )
        return 1
    finally:
        for process in reversed(processes):
            terminate_process(process)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Startet das uncensored DeepSeek-Backend für Colab/Kaggle."
    )
    parser.add_argument("--profile", default="9b-q4", choices=sorted(PROFILES))
    parser.add_argument("--tunnel", default="cloudflare", choices=sorted(ALLOWED_TUNNELS))
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--work-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_backend(
        args.profile,
        args.tunnel,
        args.context_tokens,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
