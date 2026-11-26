"""ComfyUI tools for Hermes, wired to the live install on Duckets' Mac Studio.

The companion skill explains how ComfyUI works on this machine; this plugin
is the hands. It gives Hermes real tools -- status, start, stop, image and
video generation, model listing -- so generating never depends on the model
remembering shell incantations.

Ground truth baked in (verified 2026-11-26, the day a skill-only setup cost
an hour to a wrong-Python ``filelock`` chase):

* The live install is ``~/Documents/comfy/ComfyUI`` (v0.45.0), port 8188.
* The ONLY supported interpreter is ``~/ComfyUI/.venv/bin/python``.
* The ONLY supported launch redirects stdin from /dev/null; without it the
  process parks forever in a read() during startup and never binds 8188.
* comfy-cli / ``comfy launch`` are never used, for anything.
* Weights live on the Sabrent drive, symlinked into the install. An empty
  model list usually means the drive is unmounted, not that models vanished.

Image generation uses the Qwen Image 2.1 Turbo recipe (8B encoder --
the UNET expects 4096-dim conditioning; the 4B encoder's 2560-dim states
crash the sampler, verified live 2026-11-26 --
ModelSamplingAuraFlow, 4 steps / CFG 1 / euler / simple). Video uses the
proven MiniMax H3 graph shape (paired AV latent, SamplerCustomAdvanced)
with the v4 Turbo LoRA. H3 renders balloon ComfyUI to ~83-92 GB of RAM, so
the video tool checks free memory and says so in its result.

Stdlib only. Every tool returns a JSON string and fails with a clear
``{"ok": false, "error": ...}`` -- never a traceback.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

__version__ = "0.1.0"

# ---------------------------------------------------------------------------
# Ground truth for this machine
# ---------------------------------------------------------------------------

COMFY_DIR = os.path.expanduser("~/Documents/comfy/ComfyUI")
COMFY_PYTHON = os.path.expanduser("~/ComfyUI/.venv/bin/python")
OUTPUT_DIR = os.path.join(COMFY_DIR, "output")
MODELS_DIR = os.path.join(COMFY_DIR, "models")
SABRENT_ROOT = "/Volumes/Sabrent"
LOG_PATH = "/tmp/comfyui.log"

IMAGE_UNET = "qwen_image_2.1_turbo_int8_convrot.safetensors"
IMAGE_CLIP = "qwen3vl_8b_int8_convrot.safetensors"
IMAGE_VAE = "qwen_image_2.1_vae_bf16.safetensors"

VIDEO_UNET = "minimax_h3_fl2va_int8_convrot.safetensors"
VIDEO_CLIP = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
VIDEO_LORA = "minimax_h3_turbo_v4_step600_ema.safetensors"

VIDEO_RAM_WARN_GB = 45.0  # H3 peaks at ~83-92 GB; warn well before that.

_POLL_S = 2.0  # poll interval; tests set this to 0


class ComfyError(Exception):
    """ComfyUI is unreachable or answered badly."""


# ---------------------------------------------------------------------------
# Seams (module level so tests can stub them)
# ---------------------------------------------------------------------------

def _http_json(url: str, body: dict | None = None, timeout: float = 10.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore").strip()[:300]
        raise ComfyError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ComfyError(f"cannot reach {url}: {exc}") from exc
    try:
        data = json.loads(raw or b"{}")
    except json.JSONDecodeError as exc:
        raise ComfyError(f"{url} returned non-JSON") from exc
    if not isinstance(data, dict):
        raise ComfyError(f"{url} returned a non-object response")
    return data


def _run_shell(command: str, timeout: float = 15.0) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["/bin/sh", "-c", command],
        capture_output=True, text=True, timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _popen_detached(command: str) -> None:
    subprocess.Popen(
        ["/bin/sh", "-c", command],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )


def _list_dir(path: str) -> list[str]:
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def _read_tail(path: str, max_chars: int = 1200) -> str:
    try:
        with open(path, "r", errors="ignore") as fh:
            return fh.read()[-max_chars:]
    except OSError:
        return ""


def _sabrent_mounted() -> bool:
    return os.path.isdir(SABRENT_ROOT)


# ---------------------------------------------------------------------------
# Server state helpers
# ---------------------------------------------------------------------------

def _launch_command(port: int) -> str:
    """The one supported launch. Venv python + stdin redirect are mandatory."""
    return (
        f"cd {COMFY_DIR} && nohup {COMFY_PYTHON} main.py --port {port} "
        f"< /dev/null > {LOG_PATH} 2>&1 &"
    )


def _get_stats(base_url: str) -> dict | None:
    try:
        return _http_json(base_url.rstrip("/") + "/system_stats", timeout=5.0)
    except ComfyError:
        return None


def _free_ram_gb() -> float | None:
    """Available RAM from vm_stat (free + inactive + speculative pages)."""
    try:
        _rc, out, _err = _run_shell("vm_stat", timeout=10.0)
    except Exception:
        return None
    page_size = 16384
    pages: dict[str, int] = {}
    for line in out.splitlines():
        if "page size of" in line:
            try:
                page_size = int(line.split("page size of")[1].split("bytes")[0])
            except (ValueError, IndexError):
                pass
        if ":" in line:
            key, _, value = line.partition(":")
            try:
                pages[key.strip()] = int(value.strip().rstrip("."))
            except ValueError:
                continue
    available = sum(pages.get(k, 0) for k in
                    ("Pages free", "Pages inactive", "Pages speculative"))
    if not available:
        return None
    return round(available * page_size / (1024 ** 3), 1)


def _stats_ram(stats: dict | None) -> tuple[float | None, float | None]:
    """(total_gb, free_gb) from a /system_stats payload."""
    if not stats:
        return None, None
    system = stats.get("system") or {}
    total, free = system.get("ram_total"), system.get("ram_free")
    gb = lambda v: round(v / (1024 ** 3), 1) if isinstance(v, (int, float)) else None
    return gb(total), gb(free)


def _object_info_names(base_url: str, node: str, input_name: str) -> list[str]:
    data = _http_json(base_url.rstrip("/") + f"/object_info/{node}", timeout=15.0)
    try:
        options = data[node]["input"]["required"][input_name][0]
    except (KeyError, IndexError, TypeError):
        return []
    return [str(o) for o in options] if isinstance(options, list) else []


_MODEL_CATEGORIES = (
    ("diffusion_models", "UNETLoader", "unet_name"),
    ("text_encoders", "CLIPLoader", "clip_name"),
    ("vae", "VAELoader", "vae_name"),
    ("loras", "LoraLoaderModelOnly", "lora_name"),
)
_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin")


def _collect_models(base_url: str, stats: dict | None) -> dict:
    """Available models per category: from the live server, else a disk scan."""
    if stats is not None:
        models: dict[str, list[str]] = {}
        for category, node, input_name in _MODEL_CATEGORIES:
            try:
                models[category] = _object_info_names(base_url, node, input_name)
            except ComfyError:
                models[category] = []
        return {"source": "server", "models": models}
    models = {}
    for category, _node, _input in _MODEL_CATEGORIES:
        names = [n for n in _list_dir(os.path.join(MODELS_DIR, category))
                 if n.lower().endswith(_WEIGHT_SUFFIXES) and not n.startswith("put_")]
        models[category] = names
    return {"source": "disk (server down)", "models": models}


def _start_server(base_url: str, port: int, timeout_s: float) -> dict:
    """Launch via the one supported command and wait for /system_stats."""
    _popen_detached(_launch_command(port))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        stats = _get_stats(base_url)
        if stats is not None:
            return {"ok": True, "started": True, "stats": stats}
        time.sleep(_POLL_S)
    return {
        "ok": False,
        "error": (f"ComfyUI did not answer on {base_url} within {timeout_s:.0f}s. "
                  f"Log tail: {_read_tail(LOG_PATH) or '(log empty)'}"),
    }


def _wait_for_outputs(base_url: str, prompt_id: str, timeout_s: float) -> dict:
    """Poll /history until the prompt completes, errors, or time runs out."""
    deadline = time.monotonic() + timeout_s
    url = base_url.rstrip("/") + f"/history/{prompt_id}"
    while time.monotonic() < deadline:
        try:
            data = _http_json(url, timeout=10.0)
        except ComfyError:
            data = {}
        entry = data.get(prompt_id)
        if isinstance(entry, dict):
            status = entry.get("status") or {}
            if status.get("status_str") == "error" or (
                status.get("completed") and status.get("status_str") not in (None, "success")
            ):
                detail = ""
                for message in status.get("messages") or []:
                    if isinstance(message, list) and message and message[0] == "execution_error":
                        detail = json.dumps(message[1])[:400] if len(message) > 1 else ""
                        break
                return {"ok": False, "error": f"ComfyUI execution error: {detail or status}"}
            if status.get("completed"):
                return {"ok": True, "entry": entry}
        time.sleep(_POLL_S)
    return {"ok": False, "error": f"generation did not finish within {timeout_s:.0f}s "
                                  f"(prompt_id {prompt_id}); it may still complete -- "
                                  f"check {OUTPUT_DIR}"}


def _output_paths(entry: dict) -> list[str]:
    paths: list[str] = []
    outputs = entry.get("outputs") or {}
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in ("images", "videos", "gifs", "audio"):
            for item in node_out.get(key) or []:
                if not isinstance(item, dict) or not item.get("filename"):
                    continue
                if item.get("type") not in (None, "output"):
                    continue
                sub = item.get("subfolder") or ""
                paths.append(os.path.join(OUTPUT_DIR, sub, item["filename"]))
    return paths


# ---------------------------------------------------------------------------
# Workflow builders (exact graphs; see module docstring for provenance)
# ---------------------------------------------------------------------------

def build_image_workflow(prompt: str, negative: str = "", width: int = 1024,
                         height: int = 1024, seed: int = 0, steps: int = 4) -> dict:
    """Qwen Image 2.1 Turbo text-to-image, the current house recipe."""
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": IMAGE_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": IMAGE_CLIP, "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": IMAGE_VAE}},
        "4": {"class_type": "ModelSamplingAuraFlow",
              "inputs": {"model": ["1", 0], "shift": 3.0}},
        "5": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["2", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode",
              "inputs": {"clip": ["2", 0], "text": negative}},
        "7": {"class_type": "EmptySD3LatentImage",
              "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "KSampler",
              "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0],
                         "latent_image": ["7", 0], "seed": seed, "steps": steps,
                         "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple",
                         "denoise": 1.0}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage",
               "inputs": {"images": ["9", 0], "filename_prefix": "hermes_qwen"}},
    }


def build_video_workflow(prompt: str, seed: int = 0, steps: int = 6,
                         width: int = 1344, height: int = 768, length: int = 124) -> dict:
    """MiniMax H3 text-to-video with the v4 Turbo LoRA (paired AV latent graph)."""
    return {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": VIDEO_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly",
              "inputs": {"lora_name": VIDEO_LORA, "model": ["1", 0], "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader",
              "inputs": {"clip_name": VIDEO_CLIP, "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": VIDEO_VAE}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
        "7": {"class_type": "MiniMaxH3ImageToVideo",
              "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": prompt,
                         "width": width, "height": height, "length": length}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "10": {"class_type": "BasicScheduler",
               "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "11": {"class_type": "BasicGuider",
               "inputs": {"model": ["2", 0], "conditioning": ["7", 0]}},
        "12": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["8", 0], "guider": ["11", 0], "sampler": ["9", 0],
                          "sigmas": ["10", 0], "latent_image": ["7", 1]}},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}},
        "14": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["12", 0], "vae": ["5", 0]}},
        "15": {"class_type": "CreateVideo",
               "inputs": {"images": ["13", 0], "audio": ["14", 0], "fps": 24.0}},
        "16": {"class_type": "SaveVideo",
               "inputs": {"video": ["15", 0], "filename_prefix": "hermes_minimax",
                          "format": "auto", "codec": "auto"}},
    }


# ---------------------------------------------------------------------------
# Plugin registration
# ---------------------------------------------------------------------------

def _fail(message: str) -> str:
    return json.dumps({"ok": False, "error": message})


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def register(ctx: Any) -> None:
    base_url = str(ctx.get_config("base_url", "http://127.0.0.1:8188")).rstrip("/")
    auto_start = _as_bool(ctx.get_config("auto_start", True), True)
    default_width = _as_int(ctx.get_config("default_width", 1024), 1024)
    default_height = _as_int(ctx.get_config("default_height", 1024), 1024)
    gen_timeout = float(_as_int(ctx.get_config("generation_timeout_s", 1200), 1200))
    start_timeout = float(_as_int(ctx.get_config("startup_timeout_s", 90), 90))
    parsed = urllib.parse.urlparse(base_url)
    port = parsed.port or 8188

    def ensure_server() -> tuple[dict | None, str | None]:
        """(stats, error). Starts the server first when allowed and down."""
        stats = _get_stats(base_url)
        if stats is not None:
            return stats, None
        if not auto_start:
            return None, ("ComfyUI server is down and auto_start is off. "
                          "Call comfyui_start, or enable auto_start.")
        started = _start_server(base_url, port, start_timeout)
        if not started["ok"]:
            return None, started["error"]
        return started["stats"], None

    def run_generation(workflow: dict, kind: str) -> dict:
        stats, error = ensure_server()
        if error:
            return {"ok": False, "error": error}
        started_at = time.time()
        try:
            resp = _http_json(base_url + "/prompt", {"prompt": workflow}, timeout=30.0)
        except ComfyError as exc:
            return {"ok": False, "error": str(exc)}
        if resp.get("node_errors"):
            return {"ok": False, "error": f"workflow rejected: {json.dumps(resp['node_errors'])[:400]}"}
        prompt_id = resp.get("prompt_id")
        if not prompt_id:
            return {"ok": False, "error": f"no prompt_id in response: {json.dumps(resp)[:200]}"}
        result = _wait_for_outputs(base_url, prompt_id, gen_timeout)
        if not result["ok"]:
            return {"ok": False, "error": result["error"], "prompt_id": prompt_id}
        paths = _output_paths(result["entry"])
        if not paths:
            return {"ok": False, "error": "generation completed but no output files were reported",
                    "prompt_id": prompt_id}
        return {"ok": True, "kind": kind, "prompt_id": prompt_id,
                "outputs": paths, "elapsed_s": round(time.time() - started_at, 1)}

    # -- tools ---------------------------------------------------------------

    def comfyui_status(args: dict, **_kwargs) -> str:
        stats = _get_stats(base_url)
        total_gb, free_gb = _stats_ram(stats)
        if stats is not None and free_gb is None:
            free_gb = _free_ram_gb()
        if stats is None:
            free_gb = _free_ram_gb()
        collected = _collect_models(base_url, stats)
        report = {
            "ok": True,
            "server_up": stats is not None,
            "base_url": base_url,
            "version": (stats.get("system") or {}).get("comfyui_version") if stats else None,
            "sabrent_mounted": _sabrent_mounted(),
            "ram_total_gb": total_gb,
            "ram_free_gb": free_gb,
            "models_source": collected["source"],
            "models": collected["models"],
        }
        if stats is None:
            report["hint"] = ("Server is down. Call comfyui_start (it uses the only "
                              "supported launch) or set auto_start and generate.")
            if not report["sabrent_mounted"]:
                report["warning"] = ("Sabrent is NOT mounted -- model lists will be "
                                     "empty and generation will fail until it is back.")
        return json.dumps(report)

    def comfyui_start(args: dict, **_kwargs) -> str:
        stats = _get_stats(base_url)
        if stats is not None:
            return json.dumps({"ok": True, "already_running": True,
                               "version": (stats.get("system") or {}).get("comfyui_version")})
        started = _start_server(base_url, port, start_timeout)
        if not started["ok"]:
            return _fail(started["error"])
        stats = started["stats"]
        return json.dumps({"ok": True, "started": True,
                           "version": (stats.get("system") or {}).get("comfyui_version"),
                           "sabrent_mounted": _sabrent_mounted()})

    def comfyui_stop(args: dict, **_kwargs) -> str:
        if _get_stats(base_url) is None:
            return json.dumps({"ok": True, "already_stopped": True})
        try:
            _run_shell(f'pkill -f "main.py.*{port}"', timeout=10.0)
        except Exception as exc:
            return _fail(f"pkill failed: {exc}")
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if _get_stats(base_url) is None:
                return json.dumps({"ok": True, "stopped": True})
            time.sleep(_POLL_S)
        return _fail("sent pkill but the server still answers; check the process manually")

    def comfyui_models(args: dict, **_kwargs) -> str:
        stats = _get_stats(base_url)
        collected = _collect_models(base_url, stats)
        return json.dumps({"ok": True, "server_up": stats is not None,
                           "sabrent_mounted": _sabrent_mounted(),
                           "source": collected["source"],
                           "models": collected["models"]})

    def comfyui_generate_image(args: dict, **_kwargs) -> str:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return _fail("prompt is required")
        seed = args.get("seed")
        seed = _as_int(seed, random.randint(0, 2**31 - 1)) if seed is not None else random.randint(0, 2**31 - 1)
        workflow = build_image_workflow(
            prompt,
            negative=str(args.get("negative") or ""),
            width=_as_int(args.get("width"), default_width),
            height=_as_int(args.get("height"), default_height),
            seed=seed,
            steps=_as_int(args.get("steps"), 4),
        )
        result = run_generation(workflow, "image")
        if result.get("ok"):
            result["seed"] = seed
            result["model"] = IMAGE_UNET
        return json.dumps(result)

    def comfyui_generate_video(args: dict, **_kwargs) -> str:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return _fail("prompt is required")
        # Memory check first: H3 balloons ComfyUI to ~83-92 GB at render time.
        stats = _get_stats(base_url)
        _total, free_gb = _stats_ram(stats)
        if free_gb is None:
            free_gb = _free_ram_gb()
        memory_warning = None
        if free_gb is not None and free_gb < VIDEO_RAM_WARN_GB:
            memory_warning = (
                f"Only ~{free_gb} GB RAM free. H3 renders balloon ComfyUI to "
                f"83-92 GB and macOS may kill it mid-render (jetsam). Free "
                f"memory first if this render dies silently.")
        seed = args.get("seed")
        seed = _as_int(seed, random.randint(0, 2**31 - 1)) if seed is not None else random.randint(0, 2**31 - 1)
        workflow = build_video_workflow(
            prompt,
            seed=seed,
            steps=_as_int(args.get("steps"), 6),
            width=_as_int(args.get("width"), 1344),
            height=_as_int(args.get("height"), 768),
            length=_as_int(args.get("length"), 124),
        )
        result = run_generation(workflow, "video")
        result["free_ram_gb"] = free_gb
        result["memory_warning"] = memory_warning
        if result.get("ok"):
            result["seed"] = seed
            result["model"] = VIDEO_UNET
            result["lora"] = VIDEO_LORA
        return json.dumps(result)

    def safe(fn):
        def run(args: dict, **kwargs) -> str:
            try:
                return fn(args or {}, **kwargs)
            except Exception as exc:  # never hand Hermes a traceback
                return _fail(f"{type(exc).__name__}: {exc}")
        return run

    ctx.register_tool(
        name="comfyui_status", toolset="comfyui-hermes",
        schema={"name": "comfyui_status",
                "description": "Check the local ComfyUI server: up/down, version, Sabrent mounted, free RAM, and the model lists per category.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
        handler=safe(comfyui_status), emoji="🖼️",
        description="ComfyUI server status")
    ctx.register_tool(
        name="comfyui_start", toolset="comfyui-hermes",
        schema={"name": "comfyui_start",
                "description": "Start the local ComfyUI server the one supported way (no-op if already up) and wait until it answers.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
        handler=safe(comfyui_start), emoji="▶️",
        description="Start ComfyUI")
    ctx.register_tool(
        name="comfyui_stop", toolset="comfyui-hermes",
        schema={"name": "comfyui_stop",
                "description": "Stop the local ComfyUI server and confirm the port is dead. Do this when generation work is done -- ComfyUI holds a lot of RAM.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
        handler=safe(comfyui_stop), emoji="⏹️",
        description="Stop ComfyUI")
    ctx.register_tool(
        name="comfyui_generate_image", toolset="comfyui-hermes",
        schema={"name": "comfyui_generate_image",
                "description": "Generate an image with Qwen Image 2.1 Turbo on the local ComfyUI. Auto-starts the server if needed. Returns the output file path.",
                "parameters": {"type": "object",
                               "properties": {
                                   "prompt": {"type": "string", "description": "What to draw, in natural language."},
                                   "negative": {"type": "string", "description": "Optional negative prompt (rarely needed with Turbo)."},
                                   "width": {"type": "integer", "description": "Default 1024."},
                                   "height": {"type": "integer", "description": "Default 1024."},
                                   "seed": {"type": "integer", "description": "Optional; random when omitted."},
                                   "steps": {"type": "integer", "description": "Default 4 (Turbo recipe)."}},
                               "required": ["prompt"], "additionalProperties": False}},
        handler=safe(comfyui_generate_image), emoji="🎨",
        description="Generate an image (Qwen Turbo)")
    ctx.register_tool(
        name="comfyui_generate_video", toolset="comfyui-hermes",
        schema={"name": "comfyui_generate_video",
                "description": "Generate a short video with MiniMax H3 + v4 Turbo LoRA on the local ComfyUI (1344x768, ~5s, native audio). Heavy: ComfyUI can balloon to 83-92 GB RAM while rendering. Returns the output file path plus a memory check.",
                "parameters": {"type": "object",
                               "properties": {
                                   "prompt": {"type": "string", "description": "Scene + motion description; H3 also takes sound cues (e.g. 'rain sounds', 'dialogue: ...')."},
                                   "seed": {"type": "integer", "description": "Optional; random when omitted."},
                                   "steps": {"type": "integer", "description": "Default 6 (v4 Turbo LoRA range is 6-8)."},
                                   "width": {"type": "integer", "description": "Default 1344."},
                                   "height": {"type": "integer", "description": "Default 768."},
                                   "length": {"type": "integer", "description": "Frames; default 124 (~5.2s at 24fps)."}},
                               "required": ["prompt"], "additionalProperties": False}},
        handler=safe(comfyui_generate_video), emoji="🎬",
        description="Generate a video (MiniMax H3)")
    ctx.register_tool(
        name="comfyui_models", toolset="comfyui-hermes",
        schema={"name": "comfyui_models",
                "description": "List the models actually available to ComfyUI per category (diffusion, text encoders, VAEs, LoRAs) -- from the live server when up, from a disk scan when down.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
        handler=safe(comfyui_models), emoji="📚",
        description="List ComfyUI models")
