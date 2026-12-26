"""Fair Step 2 benchmark runner for OpenVINO GenAI (CPU or GPU).
Runs in its own subprocess so Windows PeakWorkingSetSize is exact for this backend."""
from __future__ import annotations

import ctypes
import json
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import openvino_genai as genai

from sarvam_voice.local_llm import parse

MODEL = Path("models/sarvam-30b-int4-ov")


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_rss_gb() -> float:
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    h = k32.GetCurrentProcess()
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    if not psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
        return -1.0
    return round(pmc.PeakWorkingSetSize / (1024 ** 3), 2)


def main():
    device = sys.argv[1]
    prompt_file = Path(sys.argv[2])
    tool_prompt_file = Path(sys.argv[3])
    out_file = Path(sys.argv[4])
    runs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    prefix_cache = sys.argv[6] == "1" if len(sys.argv) > 6 else False
    extra_config = json.loads(sys.argv[7]) if len(sys.argv) > 7 else {}

    prompt_text = prompt_file.read_text(encoding="utf-8")
    tool_prompt_text = tool_prompt_file.read_text(encoding="utf-8")

    t_load0 = time.perf_counter()
    sched = genai.SchedulerConfig()
    sched.enable_prefix_caching = prefix_cache
    sched.cache_size = 1
    pipe = genai.LLMPipeline(str(MODEL), device, scheduler_config=sched, **extra_config)
    load_s = round(time.perf_counter() - t_load0, 2)
    tok = pipe.get_tokenizer()

    # 1. Fixed 256-token prompt, 64 output tokens (ignore_eos=True)
    enc = tok.encode(prompt_text, add_special_tokens=False)
    n_prompt = int(enc.input_ids.shape[1])
    cfg = genai.GenerationConfig()
    cfg.max_new_tokens = 64
    cfg.min_new_tokens = 64
    cfg.ignore_eos = True
    cfg.do_sample = False

    # Warmup
    pipe.generate(enc, cfg)

    bench_runs = []
    for r in range(runs):
        t0 = time.perf_counter()
        res = pipe.generate(enc, cfg)
        wall_s = time.perf_counter() - t0
        pm = res.perf_metrics
        n_out = len(list(res.tokens[0]))
        ttft_ms = pm.get_ttft().mean
        # OpenVINO GenAI perf_metrics:
        # get_tpot().mean = time per output token (ms)
        # get_throughput().mean = output tokens/s
        # prefill TPS = prompt_tokens / (ttft_ms / 1000)
        tpot_ms = pm.get_tpot().mean
        out_tps = pm.get_throughput().mean
        # Also compute from wall clock as sanity check
        prefill_tps = n_prompt / (ttft_ms / 1000.0) if ttft_ms > 0 else 0.0
        bench_runs.append({
            "run": r + 1,
            "prompt_tokens": n_prompt,
            "output_tokens": n_out,
            "ttft_ms": round(ttft_ms, 1),
            "tpot_ms": round(tpot_ms, 2),
            "prompt_tps": round(prefill_tps, 1),
            "output_tps": round(out_tps, 1),
            "wall_s": round(wall_s, 3),
        })

    # 2. Full tool-call request (text in -> parsed add_todos call done)
    t_enc = tok.encode(tool_prompt_text, add_special_tokens=False)
    n_tool_prompt = int(t_enc.input_ids.shape[1])
    tcfg = genai.GenerationConfig()
    tcfg.max_new_tokens = 128
    tcfg.do_sample = False
    tcfg.eos_token_id = tok.get_eos_token_id()
    pipe.generate(t_enc, tcfg)  # warmup

    tool_runs = []
    for r in range(runs):
        t0 = time.perf_counter()
        res = pipe.generate(t_enc, tcfg)
        raw = tok.decode(list(res.tokens[0]), skip_special_tokens=False)
        said, calls = parse(raw, None)
        wall_s = time.perf_counter() - t0
        pm = res.perf_metrics
        tool_runs.append({
            "run": r + 1,
            "prompt_tokens": n_tool_prompt,
            "output_tokens": len(list(res.tokens[0])),
            "ttft_ms": round(pm.get_ttft().mean, 1),
            "output_tps": round(pm.get_throughput().mean, 1),
            "wall_s": round(wall_s, 3),
            "tool_calls": [c.function.name for c in calls],
        })

    peak_gb = peak_rss_gb()
    result = {
        "backend": f"openvino-genai ({device})",
        "device": device,
        "prefix_cache": prefix_cache,
        "extra_config": extra_config,
        "load_s": load_s,
        "peak_ram_gb": peak_gb,
        "bench_256_64": bench_runs,
        "tool_call_e2e": tool_runs,
    }
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
