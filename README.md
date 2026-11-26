# ComfyUI for Hermes

Real ComfyUI **tools** for [Hermes Agent](https://github.com/NousResearch/hermes-agent)
on Duckets' Mac Studio — not just instructions. A skill can tell the agent how
ComfyUI works on this machine; this plugin gives it hands: check the server,
start it the one supported way, generate images and video, list what's
actually installed, and shut the server down when the work is done.

Built after a skill-only setup cost an hour to a wrong-Python `filelock`
chase (2026-11-26): the agent followed generic comfy-cli guidance into the
wrong environment. The fix is to make the wrong thing impossible — the launch
method, the workflows, and the model names live in code now, not in prose the
model has to remember.

## Tools

| Tool | What it does |
|---|---|
| `comfyui_status` | Server up/down, ComfyUI version, Sabrent mounted?, free/total RAM, model lists per category |
| `comfyui_start` | No-op if up; otherwise the one supported launch, waits for `/system_stats` (log tail on failure) |
| `comfyui_stop` | Kills the server and confirms the port is dead |
| `comfyui_generate_image` | Qwen Image 2.1 Turbo text-to-image → output file path |
| `comfyui_generate_video` | MiniMax H3 text-to-video (v4 Turbo LoRA, native audio) → output file path + memory check |
| `comfyui_models` | Models per category, from the live server when up, from a disk scan when down |

Every tool returns JSON and fails as `{"ok": false, "error": ...}` — never a
traceback.

## Ground truth baked in (Mac Studio, verified 2026-11-26)

- Live install: `~/Documents/comfy/ComfyUI`, ComfyUI **0.45.0**, port **8188**.
- The **only** supported launch, used verbatim by `comfyui_start`:

  ```bash
  cd ~/Documents/comfy/ComfyUI && nohup ~/ComfyUI/.venv/bin/python main.py --port 8188 < /dev/null > /tmp/comfyui.log 2>&1 &
  ```

  The venv interpreter and the `< /dev/null` stdin redirect are both
  mandatory — without the redirect the process parks forever in a `read()`
  during startup and never binds the port. **comfy-cli / `comfy launch` are
  never used.**
- Stop: `pkill -f "main.py.*8188"`, then confirm the port stops answering.
- Weights live on `/Volumes/Sabrent/ComfyUI-models`, symlinked into the
  install. An empty model list almost always means the drive is unmounted —
  `comfyui_status` reports `sabrent_mounted` so that diagnosis is one glance.

## Recipes

**Image — Qwen Image 2.1 Turbo** (the house default):
`qwen_image_2.1_turbo_int8_convrot.safetensors` + `qwen3vl_8b` encoder
(CLIPLoader type `qwen_image`) + `qwen_image_2.1_vae_bf16`, ModelSamplingAuraFlow
shift 3.0, KSampler **4 steps / CFG 1 / euler / simple**, EmptySD3LatentImage,
1024×1024 by default. The encoder must be the 8B: this UNET expects 4096-dim
text states, and the 4B encoder's 2560-dim output crashes the sampler
(verified live 2026-11-26 — the first smoke test failed exactly that way,
and the same graph with the 8B swapped in rendered clean).

**Video — MiniMax H3 + Turbo LoRA**: `minimax_h3_fl2va_int8_convrot` +
`qwen3vl_32b_minimax_h3` encoder + fp16 video VAE / fp32 audio VAE, the
paired-AV-latent graph (`MiniMaxH3ImageToVideo` → `SamplerCustomAdvanced`,
`res_multistep`, BasicScheduler `simple`), LoRA
`minimax_h3_turbo_v4_step600_ema.safetensors` at strength 1.0, **6 steps**
default (the v4 LoRA's range is 6–8), 1344×768, 124 frames ≈ 5.2 s at 24 fps
with native audio. This is the same graph shape as the proven
`minimax-t2v-turbo` workflow, with the LoRA swapped to the newer v4 build.

## Memory discipline

H3 renders balloon ComfyUI to **~83–92 GB** on this 128 GB machine, and
macOS will jetsam-kill it mid-render if memory is tight. `comfyui_generate_video`
checks free RAM before submitting and includes `free_ram_gb` plus a
`memory_warning` in its result when headroom is low. Images are the safe
default path. When generation work is done, call `comfyui_stop` — ComfyUI
holds RAM until killed.

## Install

```bash
git clone https://github.com/Franzferdinan51/comfyui-hermes.git
cd comfyui-hermes
./install.sh            # copies plugin.yaml + __init__.py into ~/.hermes/plugins/comfyui-hermes
hermes plugins validate ~/.hermes/plugins/comfyui-hermes
hermes plugins enable comfyui-hermes
```

## Configuration

Settings live in the plugin's config schema (Settings → Plugins →
comfyui-hermes): `base_url` (default `http://127.0.0.1:8188`), `auto_start`
(default true — generation tools start a down server the supported way),
`default_width` / `default_height` (1024), `generation_timeout_s` (1200),
`startup_timeout_s` (90).

## Tests

```bash
python3 tests/test_plugin.py     # stubbed HTTP/shell seams, no server needed
```

Covered: status parsing up/down, the exact image and video workflow graphs
(model filenames, sampler settings, LoRA), start as a no-op when the server
is already up, the exact launch command when it's down, stop, disk-scan model
listing, and the error paths (missing prompt, auto_start off, execution
error, rejected workflow).

## License

MIT © Duckets.
