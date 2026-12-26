"""Fair Step 2 benchmark runner for llama.cpp (llama-server.exe) backends.
Monitors the exact server PID's PeakWorkingSetSize via Windows GetProcessMemoryInfo."""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sarvam_voice.local_llm import parse

GGUF = r"models\sarvam-30b-gguf\sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf"
PORT = 18091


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


def proc_peak_rss_gb(pid: int) -> float:
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        return -1.0
    try:
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if not psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return -1.0
        return round(pmc.PeakWorkingSetSize / (1024 ** 3), 2)
    finally:
        k32.CloseHandle(h)


def main():
    label = sys.argv[1]
    server_exe = sys.argv[2]
    prompt_file = Path(sys.argv[3])
    tool_prompt_file = Path(sys.argv[4])
    out_file = Path(sys.argv[5])
    runs = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    extra_args = sys.argv[7:]

    prompt_text = prompt_file.read_text(encoding="utf-8")
    tool_prompt_text = tool_prompt_file.read_text(encoding="utf-8")

    cmd = [
        server_exe,
        "-m", GGUF,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", "2048",
        "-np", "1",
        *extra_args,
    ]
    t_load0 = time.perf_counter()
    log_lines = []
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        cwd=str(Path(server_exe).parent.resolve()) if False else None,
    )
    url = f"http://127.0.0.1:{PORT}"
    client = httpx.Client(timeout=300)
    result = {
        "backend": label,
        "command": " ".join(cmd),
        "status": "failed",
    }
    try:
        ready = False
        for _ in range(420):
            if proc.poll() is not None:
                rem = proc.stdout.read()
                result["error"] = rem[-3000:]
                result["exit_code"] = proc.returncode
                break
            try:
                r = client.get(f"{url}/health")
                if r.status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1)
        if not ready:
            if "error" not in result:
                result["error"] = "Timed out waiting for /health after 420s"
            out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return

        load_s = round(time.perf_counter() - t_load0, 2)

        def ask(prompt, n_predict, ignore_eos, stop=None):
            payload = {
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": 0.0,
                "cache_prompt": False,
                "ignore_eos": ignore_eos,
            }
            if stop:
                payload["stop"] = stop
            t0 = time.perf_counter()
            r = client.post(f"{url}/completion", json=payload)
            wall_s = time.perf_counter() - t0
            r.raise_for_status()
            return r.json(), wall_s

        # 1. 256-token prompt, 64 output tokens
        ask(prompt_text, 64, True)  # warmup
        bench_runs = []
        for i in range(runs):
            data, wall_s = ask(prompt_text, 64, True)
            tm = data.get("timings") or {}
            bench_runs.append({
                "run": i + 1,
                "prompt_tokens": tm.get("prompt_n"),
                "output_tokens": tm.get("predicted_n"),
                "ttft_ms": round(tm.get("prompt_ms", 0.0), 1),
                "tpot_ms": round(tm.get("predicted_per_token_ms", 0.0), 2),
                "prompt_tps": round(tm.get("prompt_per_second", 0.0), 1),
                "output_tps": round(tm.get("predicted_per_second", 0.0), 1),
                "wall_s": round(wall_s, 3),
            })

        # 2. Full tool-call request (text in -> parsed add_todos done)
        ask(tool_prompt_text, 128, False, stop=["<|end_of_turn|>"])  # warmup
        tool_runs = []
        for i in range(runs):
            data, wall_s = ask(tool_prompt_text, 128, False, stop=["<|end_of_turn|>"])
            tm = data.get("timings") or {}
            raw = data.get("content", "")
            _, calls = parse(raw, None)
            tool_runs.append({
                "run": i + 1,
                "prompt_tokens": tm.get("prompt_n"),
                "output_tokens": tm.get("predicted_n"),
                "ttft_ms": round(tm.get("prompt_ms", 0.0), 1),
                "output_tps": round(tm.get("predicted_per_second", 0.0), 1),
                "wall_s": round(wall_s, 3),
                "tool_calls": [c.function.name for c in calls],
            })

        peak_gb = proc_peak_rss_gb(proc.pid)
        result.update({
            "status": "ok",
            "load_s": load_s,
            "peak_ram_gb": peak_gb,
            "bench_256_64": bench_runs,
            "tool_call_e2e": tool_runs,
        })
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        client.close()
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
