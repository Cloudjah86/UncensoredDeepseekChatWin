from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from backend import launcher
from deepseek_remote.core.connection_code import parse_connection_code


def test_profile_and_context_validation() -> None:
    assert launcher.validate_profile("9b-q4").min_vram_gb == 12
    assert launcher.validate_profile("4b-q4").min_vram_gb == 6
    with pytest.raises(launcher.LauncherError):
        launcher.validate_profile("27b")
    assert launcher.validate_context_tokens(16384) == 16384
    assert launcher.validate_context_tokens(65536) == 65536
    with pytest.raises(launcher.LauncherError):
        launcher.validate_context_tokens(16383)
    with pytest.raises(launcher.LauncherError):
        launcher.validate_context_tokens(65537)
    with pytest.raises(launcher.LauncherError):
        launcher.validate_context_tokens(True)
    assert launcher.validate_tunnel("cloudflare") == "cloudflare"
    assert launcher.validate_tunnel("ngrok") == "ngrok"
    with pytest.raises(launcher.LauncherError):
        launcher.validate_tunnel("other")


def make_runner(returncode: int = 0, stdout: str = "15360\n"):
    def runner(command, **kwargs):
        assert command[0] == "nvidia-smi"
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

    return runner


def test_preflight_accepts_adequate_gpu() -> None:
    assert launcher.preflight_gpu("9b-q4", runner=make_runner(stdout="15360\n")) == 15360
    assert launcher.preflight_gpu("4b-q4", runner=make_runner(stdout="8192\n")) == 8192


def test_preflight_rejects_too_little_vram_with_4b_recommendation() -> None:
    with pytest.raises(launcher.PreflightError) as excinfo:
        launcher.preflight_gpu("9b-q4", runner=make_runner(stdout="8192\n"))
    message = str(excinfo.value)
    assert "9b-q4" in message
    assert "4b-q4" in message


def test_preflight_rejects_missing_gpu() -> None:
    with pytest.raises(launcher.PreflightError):
        launcher.preflight_gpu("9b-q4", runner=make_runner(returncode=1, stdout=""))

    def missing_runner(command, **kwargs):
        raise FileNotFoundError("nvidia-smi")

    with pytest.raises(launcher.PreflightError) as excinfo:
        launcher.preflight_gpu("4b-q4", runner=missing_runner)
    assert "GPU" in str(excinfo.value)


def test_parse_vram_mib() -> None:
    assert launcher.parse_vram_mib("15360\n8192\n") == [15360, 8192]
    assert launcher.parse_vram_mib("15360 MiB\n") == [15360]
    assert launcher.parse_vram_mib("") == []


def test_extract_hf_metadata_for_actual_profile_files() -> None:
    payload = [
        {
            "type": "file",
            "path": "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf",
            "size": 5780092768,
            "lfs": {
                "oid": "b4363b5710a29a03cab49bc10df92ca688f891eba1a63cae912e4d96f3fd7a65",
                "size": 5780092768,
            },
        },
        {
            "type": "file",
            "path": "DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf",
            "size": 2783449152,
            "lfs": {
                "oid": "1f4fc7260a536f3fbbb9bf23fe85f6fe7e544b7a858bedb6fc7f7000e7622b81",
                "size": 2783449152,
            },
        },
    ]
    info = launcher.extract_hf_file_metadata(payload, launcher.PROFILES["9b-q4"].filename)
    assert info.size == 5780092768
    assert info.sha256 == "b4363b5710a29a03cab49bc10df92ca688f891eba1a63cae912e4d96f3fd7a65"
    with pytest.raises(launcher.LauncherError):
        launcher.extract_hf_file_metadata(payload, "missing.gguf")


def test_fetch_hf_metadata_uses_pinned_api() -> None:
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json=[
                {
                    "path": "test.gguf",
                    "size": 4,
                    "lfs": {"oid": "a" * 64, "size": 4},
                }
            ],
        )

    info = launcher.fetch_hf_file_metadata(
        "test.gguf", transport=httpx.MockTransport(handler)
    )
    assert info.sha256 == "a" * 64
    assert launcher.HF_REVISION in captured["url"]
    assert launcher.HF_REPO in captured["url"]


def test_download_file_verifies_checksum_and_skips_existing(tmp_path: Path) -> None:
    payload = b"hello world"
    digest = hashlib.sha256(payload).hexdigest()
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=payload)

    dest = tmp_path / "file.bin"
    launcher.download_file(
        "https://example.test/file.bin",
        dest,
        expected_sha256=digest,
        expected_size=len(payload),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    assert dest.read_bytes() == payload
    assert calls == 1
    launcher.download_file(
        "https://example.test/file.bin",
        dest,
        expected_sha256=digest,
        expected_size=len(payload),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    assert calls == 1


def test_download_file_resumes_partial_file(tmp_path: Path) -> None:
    full = b"hello world"
    digest = hashlib.sha256(full).hexdigest()
    dest = tmp_path / "file.bin"
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(b"hello ")
    captured_range = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_range["range"] = request.headers.get("range")
        return httpx.Response(
            206,
            content=b"world",
            headers={"Content-Range": "bytes 6-10/11"},
        )

    launcher.download_file(
        "https://example.test/file.bin",
        dest,
        expected_sha256=digest,
        expected_size=len(full),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    assert captured_range["range"] == "bytes=6-"
    assert dest.read_bytes() == full
    assert not part.exists()


def test_download_file_rejects_wrong_checksum(tmp_path: Path) -> None:
    payload = b"tampered"
    dest = tmp_path / "file.bin"
    with pytest.raises(launcher.DownloadError):
        launcher.download_file(
            "https://example.test/file.bin",
            dest,
            expected_sha256="0" * 64,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=payload)),
            retries=1,
            sleep=lambda _: None,
        )
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


def test_extract_archive_rejects_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("../evil.txt")
        data = b"evil"
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(launcher.DownloadError):
        launcher.extract_archive(archive, tmp_path / "out")


def test_tunnel_url_extraction() -> None:
    cloudflare_log = (
        "2026-12-31T00:00:00Z INF +--------------------------------------------------------------------------------------------+\n"
        "2026-12-31T00:00:00Z INF |  https://abc-def-123.trycloudflare.com  |\n"
    )
    assert launcher.extract_cloudflare_url(cloudflare_log) == "https://abc-def-123.trycloudflare.com"
    assert launcher.extract_tunnel_url(cloudflare_log, "cloudflare") == "https://abc-def-123.trycloudflare.com"
    assert launcher.extract_cloudflare_url("http://insecure.trycloudflare.com") is None

    ngrok_log = (
        '{"lvl":"info","msg":"no browser","url":"http://localhost:4040"}\n'
        '{"lvl":"info","msg":"started tunnel","name":"command_line","url":"https://abcd-123.ngrok-free.app"}\n'
    )
    assert launcher.extract_ngrok_url(ngrok_log) == "https://abcd-123.ngrok-free.app"
    assert launcher.extract_tunnel_url(ngrok_log, "ngrok") == "https://abcd-123.ngrok-free.app"
    assert launcher.extract_ngrok_url('{"url":"http://abcd.ngrok-free.app"}') is None
    api_payload = '{"tunnels":[{"public_url":"https://x.ngrok.app"}]}'
    assert launcher.extract_ngrok_url(api_payload) == "https://x.ngrok.app"


def test_sanitize_log_removes_secrets_and_bearer() -> None:
    text = f"key={SECRET_VALUE} Authorization: Bearer abc.def.ghi token2={SECRET_VALUE}"
    sanitized = launcher.sanitize_log(text, [SECRET_VALUE])
    assert SECRET_VALUE not in sanitized
    assert "abc.def.ghi" not in sanitized
    assert "[entfernt]" in sanitized


SECRET_VALUE = "super-secret-value-123"


def test_build_llama_command_contains_pinned_flags_without_api_key() -> None:
    binary = Path("/opt/llama-server")
    model = Path("/models/m.gguf")
    command = launcher.build_llama_command(binary, model, 32768)
    assert command[0] == str(binary)
    assert command[command.index("-m") + 1] == str(model)
    assert command[command.index("--alias") + 1] == "deepseek-v4-uncensored"
    assert command[command.index("--ctx-size") + 1] == "32768"
    assert "--jinja" in command
    assert "--no-webui" in command
    assert command[command.index("--reasoning-format") + 1] == "deepseek"
    assert command[command.index("--sse-ping-interval") + 1] == "15"
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8080"
    assert "LLAMA_API_KEY" not in " ".join(command)
    assert not any("Bearer" in part for part in command)


def test_llama_startup_hint_for_oom() -> None:
    hint = launcher.llama_startup_hint("CUDA error: out of memory", "9b-q4")
    assert "4b-q4" in hint
    hint = launcher.llama_startup_hint("normal shutdown", "9b-q4")
    assert "4b-q4" in hint
    hint = launcher.llama_startup_hint("CUDA error: out of memory", "4b-q4")
    assert "4b-q4" not in hint


def test_connection_code_roundtrip_with_app_codec() -> None:
    code = launcher.build_connection_code(
        "https://abc.trycloudflare.com/",
        SECRET_VALUE,
        "9b-q4",
        32768,
        "cloudflare",
        issued_at="2026-12-31T00:00:00Z",
    )
    assert code.startswith("dsv4://v1.")
    parsed = parse_connection_code(code)
    assert parsed.url == "https://abc.trycloudflare.com"
    assert parsed.api_key_value == SECRET_VALUE
    assert parsed.profile == "9b-q4"
    assert parsed.context == 32768
    assert parsed.tunnel == "cloudflare"
    assert parsed.issued_at == "2026-12-31T00:00:00Z"


def test_connection_code_requires_https() -> None:
    with pytest.raises(launcher.LauncherError):
        launcher.build_connection_code("http://abc.example", SECRET_VALUE, "9b-q4", 32768, "cloudflare")


def test_self_test_requires_tool_call(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"tool_attempts": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "deepseek-v4-uncensored"}]})
        body = json.loads(request.content)
        if body.get("tools"):
            state["tool_attempts"] += 1
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Ich kann das Wetter nicht abrufen.",
                            }
                        }
                    ]
                },
            )
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"choices":[{"index":0,"delta":{"content":"Hallo"}}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    with pytest.raises(launcher.SelfTestError) as excinfo:
        launcher.run_self_test(
            "https://abc.trycloudflare.com",
            SECRET_VALUE,
            transport=httpx.MockTransport(handler),
            log=lambda _: None,
        )
    assert state["tool_attempts"] == 2
    assert "Tool-Call" in str(excinfo.value)


def test_self_test_passes_with_valid_tool_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "deepseek-v4-uncensored"}]})
        body = json.loads(request.content)
        if body.get("tools"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"Berlin","temperature":0}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        if body.get("stream"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"choices":[{"index":0,"delta":{"content":"Hallo"}}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    launcher.run_self_test(
        "https://abc.trycloudflare.com",
        SECRET_VALUE,
        transport=httpx.MockTransport(handler),
        log=lambda _: None,
    )
