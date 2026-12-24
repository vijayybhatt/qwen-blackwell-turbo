<div align="center">

# ⚡ Qwen Blackwell Turbo — **200+ tok/s Qwen4-35B-A3B on 1× RTX PRO 6000 Blackwell**

### **Self-Host Qwen4-35B-A3B with `llama.cpp` (`sm_120a`, CUDA 13.0, MTP + Vision) Behind an Anthropic & OpenAI API Gateway**

Run **Qwen4-35B-A3B-Uncensored-GGUF** at **200+ tok/s** on a single **NVIDIA RTX PRO 6000 Blackwell** GPU (`GPU_1xRTX6000`) in **Databricks** — with a drop-in dual-protocol FastAPI gateway for **Claude Code, Cursor, Cline, Roo Code, OpenCode, and LiteLLM**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Throughput](https://img.shields.io/badge/Throughput-200%2B%20tok%2Fs-FF6B00)](#how-it-hits-200-toks-on-1x-rtx-pro-6000-blackwell)
[![GPU](https://img.shields.io/badge/GPU-RTX%20PRO%206000%20Blackwell%20(sm__120a)-76B900?logo=nvidia&logoColor=white)](#requirements)
[![Databricks](https://img.shields.io/badge/Databricks-Serverless%20GPU%20%7C%20Unity%20Catalog-FF3621?logo=databricks&logoColor=white)](#requirements)
[![Inference](https://img.shields.io/badge/Inference-llama.cpp%20%7C%20CUDA%2013.0-8A2BE2)](https://github.com/ggml-org/llama.cpp)
[![Context](https://img.shields.io/badge/Context-1M%20Total%20%7C%203%20Slots-10B981)](#how-it-hits-200-toks-on-1x-rtx-pro-6000-blackwell)
[![Protocols](https://img.shields.io/badge/API-Anthropic%20%2B%20OpenAI%20v3.1.0-0EA5E9)](#api-endpoints)

[How It Hits 200+ tok/s](#how-it-hits-200-toks-on-1x-rtx-pro-6000-blackwell) • [Quick Start](#quick-start) • [Architecture](#architecture) • [API Endpoints](#api-endpoints) • [Client Setup](#client-setup) • [FAQ](#faq)

</div>

---

## Why Qwen Blackwell Turbo?

Turn a single **NVIDIA RTX PRO 6000 Blackwell** (`GPU_1xRTX6000`, ~94.4 GB VRAM) in Databricks into a blazing-fast, **private, self-hosted coding & reasoning API** — no third-party LLM bills, full data ownership, and drop-in compatibility with every major AI coding client.

- **Drop-In Anthropic + OpenAI Dual Protocol** — Works simultaneously with **Claude Code** (`/v1/messages`) and **Cursor / Cline / Roo Code / OpenCode / LiteLLM** (`/v1/chat/completions`).
- **Blackwell-Native Performance** — Compiles `llama.cpp` (`llama-server`) from source for `sm_120a` / CUDA 13.0 with Flash Attention and external **MTP speculative decoding**, cached permanently in a Unity Catalog Volume.
- **Vision + Reasoning Effort Controls** — Includes the BF16 vision projector (`mmproj`) and dynamic reasoning suffixes (`:none`, `:low`, `:medium`, `:high`, `:xhigh`, `:max`).
- **4-Tier Automatic GPU Fallback** — Starts with full GPU offload + F16 KV cache + MTP, automatically stepping down to Q8 KV cache, CPU-offloaded embeddings, or no-MTP if VRAM is tight.
- **Optional Cloudflare Named Tunnel** — Keep it strictly local (`127.0.0.1:8001`) or expose it securely via a persisted `cloudflared` tunnel with API key auth and rate limiting.

---

## How It Hits 200+ tok/s on 1× RTX PRO 6000 Blackwell

Most default `llama.cpp` builds leave huge performance on the table on Blackwell GPUs. This setup combines five specific optimizations in one notebook:

1. **Native Blackwell `sm_120a` compilation (CUDA 13.0)** — Compiles `llama-server` directly from source with `-DCMAKE_CUDA_ARCHITECTURES=120a` (no slow fallback PTX/generic kernels).
2. **External MTP Speculative Decoding (`draft-mtp`, depth `2`)** — Pairs `Qwen4-35B-A3B` with its dedicated MTP draft head (`SERVER_MTP_DRAFT_MAX = 2`) for major decode speedups with zero quality loss.
3. **Full GPU Offload + Flash Attention + Backend Sampling** — Keeps weights, vision projector, and KV cache in 94.4 GB VRAM (`--n-gpu-layers 999 --flash-attn on --backend-sampling`).
4. **32 GB Host RAM Prompt Cache (`--cache-ram 32768`)** — Instant KV prefix reuse across multi-turn sessions in Claude Code, Cursor, and Cline.
5. **High-Throughput Tensor Core Prefill** — `batch-size = 4096` and `ubatch-size = 1024` paired with fast local NVMe staging (`/tmp/qwen4_databricks`).

| Specialty | Configured Value | Why It Matters |
| :--- | :--- | :--- |
| **Total Context Window** | `1,048,576` tokens (`3` parallel slots) | ~349K tokens per slot for concurrent coding agents |
| **Host RAM Prompt Cache** | `32 GB` (`SERVER_CACHE_RAM_MIB = 32768`) | Near-instant prefix/KV reuse across multi-turn Claude Code & Cursor sessions |
| **Blackwell Batch Tuning** | `batch = 4096` / `ubatch = 1024` | Maximizes prompt prefill throughput on Blackwell Tensor Cores |
| **MTP Speculative Decoding** | `SERVER_MTP_DRAFT_MAX = 2` | Proven optimal draft depth for `Qwen4-35B-A3B` |
| **Native Anthropic Thinking** | `DEFAULT_THINKING_BUDGET = 8192` | Supports `thinking: {type: "enabled", budget_tokens: ...}`, `tool_use`, BF16 vision & SSE |
| **Local NVMe Staging** | `/tmp/qwen4_databricks` (~1.72 TB free) | Eliminates slow FUSE object-storage I/O during model load & inference |
| **Long-Running Sessions** | `48h` Spark timeout + `5m` heartbeat | Built for all-day interactive coding sessions |
| **Tunnel & Benchmark** | HTTP/2 `cloudflared` + T4 baseline (`69.32 tok/s`) | Resilient named tunnel (gracefully detects Free Edition egress limits) + built-in 256-token benchmark |

---

## Architecture

```mermaid
flowchart LR
    CC["Claude Code (Anthropic API)"] --> GW["FastAPI Dual-Protocol Gateway (127.0.0.1:8001)"]
    OAI["Cursor / Cline / Roo Code / OpenCode / LiteLLM"] --> GW
    CF["Optional Cloudflare Named Tunnel"] -.-> GW
    GW <--> LLM["llama-server (127.0.0.1:8000 | sm_120a | MTP + Vision)"]
    LLM <--> GPU["1x NVIDIA RTX PRO 6000 Blackwell (~94.4 GB VRAM)"]
    LLM <--> Vol["Unity Catalog Volume (GGUF, mmproj, MTP, cached binary)"]
```

### What's Inside (`qwen_blackwell_turbo.ipynb`)

| Cell | Component | Description |
| :--- | :--- | :--- |
| **1** | **Config, Secrets & Egress Check** | Sets quantization profile, paths, secret loading (`env` → Secret Scope `qwen4` → widget → fallback), and checks outbound egress. |
| **2** | **Model Weights Staging** | Downloads `Qwen4-35B-A3B` GGUF once to Unity Catalog Volume and stages to local NVMe (`/tmp/qwen4_databricks`) for fast startup. |
| **3** | **Vision & MTP Staging** | Persists and stages the BF16 vision projector (`mmproj`) and external MTP speculative decoding draft head. |
| **4** | **Blackwell `llama.cpp` Builder** | Compiles `llama-server` for `sm_120a` / CUDA 13.0, handles `nvidia-nvml-dev` & stub linking automatically, and caches the verified binary on the Volume. |
| **5** | **Launch `llama-server`** | Starts single-GPU `llama-server` on `127.0.0.1:8000` with 4-tier GPU/KV-cache/MTP fallback and Anthropic/OpenAI tool-calling support. |
| **6** | **Dual-Protocol Gateway Code** | Generates the v3.1.0 FastAPI gateway supporting Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`, SSE keepalives, rate limiting, and auth. |
| **7** | **Start & Verify Gateway** | Launches the FastAPI gateway on `127.0.0.1:8001` and verifies `/health` and `/v1/models`. |
| **8** | **Optional Cloudflare Tunnel** | Starts or reuses a persisted `cloudflared` named tunnel to expose `PUBLIC_API_URL` securely. |
| **9** | **Test Suite & Benchmark** | Runs end-to-end tests (text, thinking, `tool_use`, vision, SSE streaming, OpenAI compatibility) plus a 256-token coding throughput benchmark. |
| **10** | **Client Config Printer** | Outputs ready-to-paste configs for Claude Code, OpenCode, Cline / Roo Code / Cursor / LiteLLM, and `curl`. |
| **11** | **Optional GPU Heartbeat** | Keeps the interactive Databricks GPU session alive with a 5-minute heartbeat. |

---

## API Endpoints

| Protocol | Endpoint | Description |
| :--- | :--- | :--- |
| **Anthropic** | `POST /v1/messages` | Messages API (streaming SSE, tool use, thinking, vision) |
| **Anthropic** | `POST /v1/messages/count_tokens` | Token counting endpoint |
| **OpenAI** | `POST /v1/chat/completions` | Chat Completions API (streaming SSE, tool calling, vision) |
| **OpenAI** | `POST /v1/completions` | Legacy completions endpoint |
| **Shared** | `GET /v1/models` | Lists available model aliases and reasoning-effort suffixes |
| **Shared** | `GET /health` | Server health and readiness probe |

**Gateway security & reliability:** API key auth (`x-api-key` or `Authorization: Bearer`), sliding-window rate limiting, concurrency semaphore, SSE ping keepalives, and automatic `max_tokens` clamping.

### Reasoning Effort Suffixes

Append a suffix to the model name to toggle or tune thinking budgets per request — no server restart required:

`Qwen 4:none` • `Qwen 4:low` • `Qwen 4:medium` • `Qwen 4:high` • `Qwen 4:xhigh` • `Qwen 4:max`

---

## Quant Profiles

Configured via `QUANT_PROFILE` in **Cell 1** (default model: [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF)):

| Profile | Approx. Size | Best For |
| :--- | :--- | :--- |
| `Q8_0` | ~59.4 GB | **Default / highest quality** — fits comfortably in 94.4 GB VRAM with vision + MTP |
| `Q6_K` | ~48.0 GB | Balanced quality with extra VRAM headroom for larger context |
| `Q4_K_M` | ~36.0 GB | Fastest download and maximum multi-slot headroom |

> You can also swap in any other `llama.cpp`-compatible GGUF model by editing the model profile configuration in **Cell 1**.

---

## Requirements

- **Compute:** Databricks GPU notebook with a single **NVIDIA RTX PRO 6000 Blackwell** (`GPU_1xRTX6000`, ~94.4 GB VRAM, `databricks_ai_v6` or compatible CUDA 13.0 environment).
- **Storage:** Unity Catalog Volume accessible at `/Volumes/Qwen/ai/model` (update `BASE_DIR` in Cell 1 to match your catalog/schema/volume).
- **Outbound egress:** `huggingface.co` (model downloads), `api.github.com` (`llama.cpp` / `cloudflared`), and optionally Cloudflare (only needed for public tunnel mode).

---

## Secrets Configuration

Secrets are loaded in priority order: **environment variable → Databricks Secret Scope (`qwen4`) → Databricks widget → optional direct fallback**.

| Name | Required | Purpose |
| :--- | :--- | :--- |
| `QWEN_API_KEY` | Optional | Client API key for the FastAPI gateway. If unset, a secure ephemeral key is generated per session. |
| `HF_TOKEN` | Optional | Hugging Face token for faster downloads or gated repos. |
| `CLOUDFLARE_TUNNEL_TOKEN` | Optional | Enables the persisted `cloudflared` named tunnel to expose `PUBLIC_API_URL`. Leave empty for local-only mode (`http://127.0.0.1:8001`). |

> Never hardcode tokens or API keys in committed notebooks. Keep `SHOW_FULL_KEY = False` in **Cell 10** before sharing screenshots or notebook outputs.

---

## Quick Start

1. Import [`qwen_blackwell_turbo.ipynb`](./qwen_blackwell_turbo.ipynb) into Databricks and attach it to a `GPU_1xRTX6000` cluster.
2. In **Cell 1**, adjust `BASE_DIR` (if not using `/Volumes/Qwen/ai/model`), `QUANT_PROFILE`, and `PUBLIC_API_URL` (if using a Cloudflare tunnel).
3. Run **Cells 1–7** to stage models, build `llama.cpp`, start `llama-server` (`127.0.0.1:8000`), and launch the FastAPI gateway (`127.0.0.1:8001`).
4. *(Optional)* Run **Cell 8** to bring up the Cloudflare Named Tunnel.
5. Run **Cell 9** to verify text, thinking, `tool_use`, vision, SSE streaming, OpenAI compatibility, and throughput.
6. Run **Cell 10** to print ready-to-paste client configs.
7. *(Optional)* Run **Cell 11** to keep the interactive GPU session alive with a 5-minute heartbeat.

---

## Client Setup

### Claude Code (`~/.claude/settings.json`)

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "https://your-api.example.com",
    "ANTHROPIC_AUTH_TOKEN": "<YOUR_QWEN_API_KEY>",
    "ANTHROPIC_MODEL": "Qwen 4"
  }
}
```

### OpenAI-Compatible Clients (Cline, Roo Code, Cursor, LiteLLM, OpenCode)

- **Base URL:** `https://your-api.example.com/v1` (or `http://127.0.0.1:8001/v1` locally)
- **API Key:** `<YOUR_QWEN_API_KEY>`
- **Model ID:** `Qwen 4` (or `Qwen 4:none`, `Qwen 4:low`, `Qwen 4:medium`, `Qwen 4:high`, `Qwen 4:xhigh`, `Qwen 4:max`)

### Quick `curl` Test

```bash
curl https://your-api.example.com/v1/chat/completions \
  -H "Authorization: Bearer <YOUR_QWEN_API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen 4:low",
    "messages": [{"role": "user", "content": "Write a Python binary search."}]
  }'
```

---

## FAQ

### How do I get 200+ tok/s with Qwen4-35B-A3B on RTX PRO 6000 Blackwell?
Compile `llama.cpp` natively for `sm_120a` / CUDA 13.0 (Cell 4), enable Flash Attention + backend sampling + external MTP speculative decoding (`SERVER_MTP_DRAFT_MAX = 2`, Cell 5), and stage weights to local NVMe instead of FUSE object storage. This notebook automates every step.

### Can I use Qwen4-35B-A3B locally with Claude Code, Cursor, or Cline?
Yes. Cell 6 & Cell 7 launch a dual-protocol FastAPI gateway exposing both **Anthropic Messages API** (`/v1/messages` for **Claude Code**) and **OpenAI Chat Completions API** (`/v1/chat/completions` for **Cursor, Cline, Roo Code, OpenCode, and LiteLLM**) with full streaming, tool calling, thinking blocks, and vision.

### How do I fix `nvml.h` / stub linking when compiling `llama.cpp` on CUDA 13.0?
Cell 4 automatically installs `nvidia-nvml-dev` via pip if `nvml.h` is missing from the system CUDA toolkit, links `libcuda.so` / `libnvidia-ml.so` stubs cleanly, and caches the verified `llama-server` binary in your Unity Catalog Volume so it only builds once.

### Can I switch to a different GGUF model or quantization?
Yes. Edit `QUANT_PROFILE` (`Q8_0`, `Q6_K`, `Q4_K_M`) or add your own Hugging Face repo to `MODEL_PROFILES` in **Cell 1**.

### Can I run this outside Databricks (e.g., RunPod, Vast.ai, or bare-metal Linux)?
Yes. The `llama.cpp` build flags (`-DCMAKE_CUDA_ARCHITECTURES=120a`), launch arguments (Cell 5), and FastAPI gateway code (Cell 6) work directly on any Linux machine with an RTX PRO 6000 Blackwell GPU and CUDA 13.0 — just replace the Unity Catalog Volume paths with local disk paths.

---

## License

This project is licensed under the [MIT License](./LICENSE) — free for personal and commercial use.
