"""Tests for the comfyui-hermes plugin.

Run: python -m pytest tests/ -q   (or plain: python tests/test_plugin.py)
The ComfyUI server is stubbed at the plugin's _http_json seam; process
control is stubbed at _run_shell / _popen_detached.
"""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("comfyui_hermes", ROOT / "__init__.py")
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)
plugin._POLL_S = 0

GB = 1024 ** 3
STATS = {
    "system": {"os": "darwin", "comfyui_version": "0.45.0",
               "python_version": "3.12.16", "ram_total": 128 * GB, "ram_free": 64 * GB},
    "devices": [{"name": "mps", "type": "mps", "vram_total": 128 * GB, "vram_free": 100 * GB}],
}
OBJECT_INFO = {
    "UNETLoader": {"input": {"required": {"unet_name": [["qwen_image_2.1_turbo_int8_convrot.safetensors",
                                                          "minimax_h3_fl2va_int8_convrot.safetensors"]]}}},
    "CLIPLoader": {"input": {"required": {"clip_name": [["qwen3vl_8b_int8_convrot.safetensors"]]}}},
    "VAELoader": {"input": {"required": {"vae_name": [["qwen_image_2.1_vae_bf16.safetensors"]]}}},
    "LoraLoaderModelOnly": {"input": {"required": {"lora_name": [["minimax_h3_turbo_v4_step600_ema.safetensors"]]}}},
}
HISTORY_OK = {"abc": {
    "status": {"status_str": "success", "completed": True, "messages": []},
    "outputs": {"10": {"images": [{"filename": "hermes_qwen_00001_.png",
                                   "subfolder": "", "type": "output"}]}},
}}
HISTORY_ERR = {"abc": {
    "status": {"status_str": "error", "completed": True,
               "messages": [["execution_error", {"exception_message": "boom"}]]},
    "outputs": {},
}}


class FakeCtx:
    def __init__(self, config=None):
        self.config = config or {}
        self.tools = {}

    def get_config(self, key, default=None):
        return self.config.get(key, default)

    def register_tool(self, name, toolset, schema, handler, emoji=None, description=None):
        self.tools[name] = handler


class FakeHTTP:
    def __init__(self):
        self.up = True
        self.fail_stats = 0
        self.history = HISTORY_OK
        self.prompt_response = {"prompt_id": "abc", "node_errors": {}}
        self.prompt_bodies = []

    def __call__(self, url, body=None, timeout=10.0):
        if url.endswith("/system_stats"):
            if self.fail_stats > 0:
                self.fail_stats -= 1
                raise plugin.ComfyError("down")
            if not self.up:
                raise plugin.ComfyError("down")
            return STATS
        if "/object_info/" in url:
            if not self.up:
                raise plugin.ComfyError("down")
            return {url.rsplit("/", 1)[1]: OBJECT_INFO[url.rsplit("/", 1)[1]]}
        if url.endswith("/prompt"):
            if not self.up:
                raise plugin.ComfyError("down")
            self.prompt_bodies.append(body)
            return self.prompt_response
        if "/history/" in url:
            if not self.up:
                raise plugin.ComfyError("down")
            return self.history
        raise AssertionError(f"unexpected url {url}")


def make_ctx(config=None, backend=None):
    backend = backend or FakeHTTP()
    plugin._http_json = backend
    plugin._sabrent_mounted = lambda: True
    ctx = FakeCtx(config)
    plugin.register(ctx)
    return ctx, backend


def test_registers_all_tools():
    ctx, _ = make_ctx()
    assert set(ctx.tools) == {"comfyui_status", "comfyui_start", "comfyui_stop",
                              "comfyui_generate_image", "comfyui_generate_video",
                              "comfyui_models"}


def test_status_up_parsing():
    ctx, _ = make_ctx()
    report = json.loads(ctx.tools["comfyui_status"]({}))
    assert report["ok"] and report["server_up"] is True
    assert report["version"] == "0.45.0"
    assert report["ram_total_gb"] == 128.0 and report["ram_free_gb"] == 64.0
    assert report["sabrent_mounted"] is True
    assert report["models_source"] == "server"
    assert "qwen_image_2.1_turbo_int8_convrot.safetensors" in report["models"]["diffusion_models"]


def test_status_down():
    backend = FakeHTTP()
    backend.up = False
    plugin._list_dir = lambda path: []
    plugin._free_ram_gb = lambda: 12.5
    ctx, _ = make_ctx(backend=backend)
    report = json.loads(ctx.tools["comfyui_status"]({}))
    assert report["ok"] and report["server_up"] is False
    assert report["version"] is None
    assert report["ram_free_gb"] == 12.5
    assert report["models_source"].startswith("disk")


def test_image_workflow_exact_recipe():
    wf = plugin.build_image_workflow("a duck", negative="blurry", width=832, height=1216, seed=7, steps=4)
    assert wf["1"]["inputs"]["unet_name"] == "qwen_image_2.1_turbo_int8_convrot.safetensors"
    assert wf["2"]["inputs"]["clip_name"] == "qwen3vl_8b_int8_convrot.safetensors"
    assert wf["2"]["inputs"]["type"] == "qwen_image"
    assert wf["3"]["inputs"]["vae_name"] == "qwen_image_2.1_vae_bf16.safetensors"
    assert wf["4"]["class_type"] == "ModelSamplingAuraFlow" and wf["4"]["inputs"]["shift"] == 3.0
    assert wf["7"]["class_type"] == "EmptySD3LatentImage"
    assert wf["7"]["inputs"]["width"] == 832 and wf["7"]["inputs"]["height"] == 1216
    k = wf["8"]["inputs"]
    assert k["steps"] == 4 and k["cfg"] == 1.0
    assert k["sampler_name"] == "euler" and k["scheduler"] == "simple"
    assert k["seed"] == 7 and k["model"] == ["4", 0]
    assert wf["5"]["inputs"]["text"] == "a duck" and wf["6"]["inputs"]["text"] == "blurry"


def test_video_workflow_exact_recipe():
    wf = plugin.build_video_workflow("waves crashing", seed=3)
    assert wf["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_int8_convrot.safetensors"
    assert wf["2"]["inputs"]["lora_name"] == "minimax_h3_turbo_v4_step600_ema.safetensors"
    assert wf["2"]["inputs"]["strength_model"] == 1.0
    assert wf["3"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    assert wf["3"]["inputs"]["type"] == "minimax"
    assert wf["4"]["inputs"]["vae_name"] == "minimax_h3_video_vae_fp16.safetensors"
    assert wf["5"]["inputs"]["vae_name"] == "minimax_h3_audio_vae_fp32.safetensors"
    assert wf["7"]["inputs"]["width"] == 1344 and wf["7"]["inputs"]["height"] == 768
    assert wf["7"]["inputs"]["length"] == 124 and wf["7"]["inputs"]["prompt"] == "waves crashing"
    assert wf["9"]["inputs"]["sampler_name"] == "res_multistep"
    assert wf["10"]["inputs"]["scheduler"] == "simple" and wf["10"]["inputs"]["steps"] == 6
    assert wf["12"]["class_type"] == "SamplerCustomAdvanced"
    assert wf["12"]["inputs"]["latent_image"] == ["7", 1]
    assert wf["14"]["class_type"] == "VAEDecodeAudio"
    assert wf["16"]["class_type"] == "SaveVideo"


def test_launch_command_is_the_supported_one():
    cmd = plugin._launch_command(8188)
    assert "Documents/comfy/ComfyUI" in cmd
    assert "ComfyUI/.venv/bin/python" in cmd
    assert "main.py --port 8188" in cmd
    assert "nohup" in cmd and "< /dev/null" in cmd
    assert "comfy launch" not in cmd and "comfy-cli" not in cmd


def test_start_noop_when_up():
    popen_calls = []
    plugin._popen_detached = lambda cmd: popen_calls.append(cmd)
    ctx, _ = make_ctx()
    report = json.loads(ctx.tools["comfyui_start"]({}))
    assert report["ok"] and report["already_running"] is True
    assert popen_calls == []


def test_start_launches_when_down():
    backend = FakeHTTP()
    backend.up = False
    popen_calls = []

    def fake_popen(cmd):
        popen_calls.append(cmd)
        backend.up = True  # the launched server comes up

    plugin._popen_detached = fake_popen
    ctx, _ = make_ctx(backend=backend)
    report = json.loads(ctx.tools["comfyui_start"]({}))
    assert report["ok"] and report["started"] is True
    assert len(popen_calls) == 1 and "main.py --port 8188" in popen_calls[0]


def test_stop_kills_and_confirms():
    backend = FakeHTTP()
    shell_calls = []

    def fake_shell(cmd, timeout=15.0):
        shell_calls.append(cmd)
        if "pkill" in cmd:
            backend.up = False
        return 0, "", ""

    plugin._run_shell = fake_shell
    ctx, _ = make_ctx(backend=backend)
    report = json.loads(ctx.tools["comfyui_stop"]({}))
    assert report["ok"] and report["stopped"] is True
    assert any('pkill -f "main.py.*8188"' in c for c in shell_calls)


def test_models_disk_scan_when_down():
    backend = FakeHTTP()
    backend.up = False

    def fake_list(path):
        if path.endswith("diffusion_models"):
            return ["qwen_image_2.1_turbo_int8_convrot.safetensors", "put_diffusion_model_files_here"]
        if path.endswith("loras"):
            return ["minimax_h3_turbo_v4_step600_ema.safetensors"]
        return []

    plugin._list_dir = fake_list
    ctx, _ = make_ctx(backend=backend)
    report = json.loads(ctx.tools["comfyui_models"]({}))
    assert report["ok"] and report["server_up"] is False
    assert report["source"].startswith("disk")
    assert report["models"]["diffusion_models"] == ["qwen_image_2.1_turbo_int8_convrot.safetensors"]
    assert report["models"]["loras"] == ["minimax_h3_turbo_v4_step600_ema.safetensors"]


def test_generate_image_happy_path():
    ctx, backend = make_ctx()
    report = json.loads(ctx.tools["comfyui_generate_image"]({"prompt": "a duck in a suit", "seed": 42}))
    assert report["ok"] and report["kind"] == "image" and report["seed"] == 42
    assert report["outputs"][0].endswith("hermes_qwen_00001_.png")
    sent = backend.prompt_bodies[0]["prompt"]
    assert sent["8"]["inputs"]["seed"] == 42


def test_generate_image_requires_prompt():
    ctx, _ = make_ctx()
    report = json.loads(ctx.tools["comfyui_generate_image"]({}))
    assert report["ok"] is False and "prompt" in report["error"]


def test_generate_image_autostart_off_and_down():
    backend = FakeHTTP()
    backend.up = False
    ctx, _ = make_ctx(config={"auto_start": False}, backend=backend)
    report = json.loads(ctx.tools["comfyui_generate_image"]({"prompt": "x"}))
    assert report["ok"] is False and "auto_start" in report["error"]


def test_generate_image_execution_error():
    backend = FakeHTTP()
    backend.history = HISTORY_ERR
    ctx, _ = make_ctx(backend=backend)
    report = json.loads(ctx.tools["comfyui_generate_image"]({"prompt": "x"}))
    assert report["ok"] is False and "execution error" in report["error"]


def test_generate_image_workflow_rejected():
    backend = FakeHTTP()
    backend.prompt_response = {"prompt_id": None, "node_errors": {"8": {"errors": ["bad"]}}}
    ctx, _ = make_ctx(backend=backend)
    report = json.loads(ctx.tools["comfyui_generate_image"]({"prompt": "x"}))
    assert report["ok"] is False and "rejected" in report["error"]


def test_free_ram_parsing():
    sample = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                100000.\n"
        "Pages inactive:                            200000.\n"
        "Pages speculative:                         50000.\n"
    )
    plugin._run_shell = lambda cmd, timeout=15.0: (0, sample, "")
    assert plugin._free_ram_gb() == 5.3


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
