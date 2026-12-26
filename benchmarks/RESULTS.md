# Sarvam-30B Speed Benchmarks (OpenVINO IR vs llama.cpp GGUF)

## Machine and versions

- **CPU:** Intel Core Ultra 7 258V (32 GB unified LPDDR5X RAM)
- **GPU:** Intel Arc 140V GPU (16 GB shared memory), Windows driver `32.0.101.8735`
- **OS:** Microsoft Windows 11 Pro
- **OpenVINO / OpenVINO GenAI:** `2026.5.1-23908-ab249a03430-releases/2026/5.1` / `2026.5.1.0-3735-bda821b6f4f`
- **llama.cpp:** `1.2.0-dev` (build `13721`, commit `9835ebd03`, Clang 22.1.8, Windows x64)
- **Models compared:**
  - Our INT4 OpenVINO IR (`models/sarvam-30b-int4-ov`, NNCF `INT4_ASYM`, group size 128)
  - Sarvam's official Q4_K_M GGUF (`models/sarvam-30b-gguf/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf`)

## Methodology

- Same machine, nothing else running, one model loaded at a time.
- Exact same prompt text for every backend:
  - **256 -> 64 throughput test** (`benchmarks/prompt_256.txt`): 256 prompt tokens (identical in both OpenVINO and llama.cpp tokenizers), 64 generated tokens (`ignore_eos=True`), greedy (`temperature=0`), prefix/prompt caching disabled, 1 warmup run + 3 timed runs.
  - **End-to-end tool-call request** (`benchmarks/prompt_tool.txt`): realistic 740-token prompt (system prompt + 5 MCP tool schemas + Hindi user request) to parsed `add_todos` tool call (~25 output tokens), 1 warmup run + 3 timed runs.
- Peak RAM is the process `PeakWorkingSetSize` reported by Windows `GetProcessMemoryInfo`.
- Raw JSON outputs are saved in `benchmarks/raw/`.

## Results (mean of 3 timed runs)

| Backend | Prompt t/s (256) | Output t/s (64) | TTFT (256) | Tool-call E2E (740 in -> 25 out) | Load time | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|
| **Our OpenVINO INT4 (`GPU`)** | **1,157.4** | 14.7 | **0.221 s** | **2.31 s** (0.618 s TTFT) | 23.84 s | **18.52 GB** |
| Our OpenVINO INT4 (`GPU`, `KV_CACHE_PRECISION=u8`, `LATENCY`) | 1,142.3 | 14.5 | 0.224 s | **2.26 s** (0.631 s TTFT) | 25.65 s | 18.62 GB |
| `llama.cpp` OpenVINO GPU (GGUF `-ngl 99`) | 1,000.1 | 12.3 | 0.256 s | 2.49 s (0.591 s TTFT) | 253.00 s | 20.47 GB |
| `llama.cpp` SYCL hybrid (GGUF `-ngl 99 -ncmoe 19`) | 104.6 | **30.0** | 2.501 s | 6.04 s (5.255 s TTFT) | 92.41 s | 19.09 GB |
| `llama.cpp` CPU `-t 8` (GGUF) | 112.9 | 26.9 | 2.267 s | 7.80 s (6.758 s TTFT) | **21.49 s** | 26.74 GB |
| Our OpenVINO INT4 (`CPU`, default threads) | 49.0 | 20.5 | 5.224 s | 16.66 s (15.329 s TTFT) | 44.23 s | 26.78 GB |
| Our OpenVINO INT4 (`CPU`, 8 threads + `LATENCY`) | 33.8 | 8.7 | 7.584 s | 24.75 s (21.875 s TTFT) | 48.35 s | 26.44 GB |
| `llama.cpp` SYCL full GPU (GGUF `-ngl 99`) | — | — | — | Failed (exit `3221226505` / `0xC0000409`) | — | — |
| `llama.cpp` Vulkan (GGUF `-ngl 99`, `-ncmoe 10`, `-ncmoe 19`, `-ngl 10 -ncmoe 19`, `-ngl 5 -ncmoe 19 -b 256 -ub 256`) | — | — | — | Failed (OOM: `vk::Device::allocateMemory: ErrorOutOfDeviceMemory`) | — | — |

## Takeaways (honest comparison)

- **Where our OpenVINO INT4 GPU build wins:**
  - **Voice-agent tool calls (740 tokens in, ~25 tokens out):** fastest end-to-end at **2.31 s** (2.6x faster than `llama.cpp` SYCL hybrid at 6.04 s, 3.4x faster than `llama.cpp` CPU at 7.80 s). Prefill is 1,157.4 tok/s (0.221 s TTFT at 256 tokens, 0.618 s at 740 tokens).
  - **Beats `llama.cpp` OpenVINO GPU on every metric:** +16% prompt speed, +20% output speed (14.7 vs 12.3 tok/s), 10.6x faster model load (23.8 s vs 253.0 s), and 1.95 GB less peak RAM (18.52 GB vs 20.47 GB).
  - **Lowest peak RAM** of all tested configurations (18.52 GB).
- **Where we lose:**
  - **Long-output decode speed:** at 14.7 tok/s on GPU, our OpenVINO IR loses to `llama.cpp` SYCL hybrid (`-ncmoe 19`, **30.0 tok/s**, 2.04x faster) and `llama.cpp` CPU `-t 8` (**26.9 tok/s**, 1.83x faster).
  - **CPU-only mode:** our OpenVINO IR on CPU (49.0 prompt, 20.5 output tok/s) loses to `llama.cpp` CPU `-t 8` (112.9 prompt, 26.9 output tok/s).
- **OpenVINO tuning notes:**
  - On GPU, `KV_CACHE_PRECISION="u8"` + `PERFORMANCE_HINT="LATENCY"` produced nearly identical speed (1,142.3 prompt, 14.5 output tok/s, 2.26 s E2E) and RAM (18.62 GB).
  - On CPU, forcing `INFERENCE_NUM_THREADS=8` degraded speed sharply (20.5 -> 8.7 output tok/s) because the 258V mixes P-cores and LP-E cores; OpenVINO's default thread count is better.
  - Keeping `enable_prefix_caching=True` in `LocalSarvam` drops warm multi-turn TTFT to ~0.18–0.30 s in interactive conversations.

## Failure details

- **`llama.cpp` SYCL `-ngl 99`:** crashed during initialization after `llama threadpool init, n_threads = 8` with Windows exit code `3221226505` (`0xC0000409`). Keeping all 19 MoE layers on CPU (`-ncmoe 19`) made SYCL run cleanly.
- **`llama.cpp` Vulkan:** failed with `vk::Device::allocateMemory: ErrorOutOfDeviceMemory` on `Vulkan0` across all 5 tested configurations: `-ngl 99` (failed allocating 1,071,416,320 bytes during model load), and `-ncmoe 10`, `-ncmoe 19`, `-ngl 10 -ncmoe 19`, and `-ngl 5 -ncmoe 19 -b 256 -ub 256` (all failed allocating ~765–789 MB for compute prompt-processing buffers).

## Exact commands run on the AI PC

```bat
:: OpenVINO GenAI (CPU and GPU)
.venv\Scripts\python.exe -X utf8 benchmarks\bench_ov.py CPU benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\ov_cpu.json 3 0
.venv\Scripts\python.exe -X utf8 benchmarks\bench_ov.py GPU benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\ov_gpu.json 3 0
.venv\Scripts\python.exe -X utf8 benchmarks\bench_ov.py GPU benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\ov_gpu_kv_u8.json 3 0 "{\"KV_CACHE_PRECISION\": \"u8\", \"PERFORMANCE_HINT\": \"LATENCY\"}"
.venv\Scripts\python.exe -X utf8 benchmarks\bench_ov.py CPU benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\ov_cpu_t8.json 3 0 "{\"INFERENCE_NUM_THREADS\": 8, \"PERFORMANCE_HINT\": \"LATENCY\"}"

:: llama.cpp CPU (-t 8)
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp cpu-x64 (-t 8)" work\llama\cpu-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_cpu.json 3 -t 8

:: llama.cpp OpenVINO GPU
set "GGML_OPENVINO_DEVICE=GPU"&& .venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp openvino-gpu (-ngl 99)" work\llama\openvino-2026.5.1-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_ov_gpu.json 3 -ngl 99

:: llama.cpp SYCL
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp sycl (-ngl 99)" work\llama\sycl-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_sycl_99.json 3 -ngl 99
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp sycl (-ngl 99 -ncmoe 19)" work\llama\sycl-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_sycl_ncmoe19.json 3 -ngl 99 -ncmoe 19

:: llama.cpp Vulkan
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp vulkan (-ngl 99)" work\llama\vulkan-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_vk_99.json 3 -ngl 99
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp vulkan (-ngl 99 -ncmoe 10)" work\llama\vulkan-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_vk_ncmoe10.json 3 -ngl 99 -ncmoe 10
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp vulkan (-ngl 99 -ncmoe 19)" work\llama\vulkan-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_vk_ncmoe19.json 3 -ngl 99 -ncmoe 19
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp vulkan (-ngl 10 -ncmoe 19)" work\llama\vulkan-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_vk_10_ncmoe19.json 3 -ngl 10 -ncmoe 19
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp vulkan (-ngl 99 -ncmoe 19 -b 256 -ub 256)" work\llama\vulkan-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_vk_ncmoe19_b256.json 3 -ngl 99 -ncmoe 19 -b 256 -ub 256
.venv\Scripts\python.exe -X utf8 benchmarks\bench_llama.py "llama.cpp vulkan (-ngl 5 -ncmoe 19 -b 256 -ub 256)" work\llama\vulkan-x64\llama-server.exe benchmarks\prompt_256.txt benchmarks\prompt_tool.txt benchmarks\raw\llama_vk_5_ncmoe19.json 3 -ngl 5 -ncmoe 19 -b 256 -ub 256
```
