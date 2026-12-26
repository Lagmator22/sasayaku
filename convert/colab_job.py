"""The whole conversion on one Colab machine (CPU, high RAM, 226 GB disk).

    colab new -s sarvam-convert --high-mem
    colab upload -s sarvam-convert convert/sarvam_moe_ov.py /content/sarvam_moe_ov.py
    colab upload -s sarvam-convert convert/chat_template.jinja /content/chat_template.jinja
    colab exec -s sarvam-convert --timeout 0 -f convert/colab_job.py
"""
import subprocess
import time

STEPS = (
    "pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu",
    "pip install -q 'optimum-intel[openvino]==2.4.1' transformers==5.15.1 "
    "openvino==2026.5.1 openvino-genai==2026.5.1.0 nncf==3.5.0 hf_xet",
    "python -W ignore sarvam_moe_ov.py prepare sarvamai/sarvam-30b work/bf16",
    "python -W ignore sarvam_moe_ov.py reference work/bf16 work/reference.pt",
    "python -W ignore sarvam_moe_ov.py export work/bf16 work/sarvam-30b-int4-ov --free-disk",
    "python -W ignore sarvam_moe_ov.py compare work/sarvam-30b-int4-ov work/reference.pt",
    "ls -la work/sarvam-30b-int4-ov",
)
for step in STEPS:
    print(f"\n### {step}", flush=True)
    started = time.time()
    with subprocess.Popen(f"cd /content && {step}", shell=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          errors="replace") as job, open("/content/job.log", "a") as log:
        for line in job.stdout:
            print(line, end="", flush=True)
            log.write(line), log.flush()
    print(f"### exit {job.returncode} after {time.time() - started:.0f} s", flush=True)
    if job.returncode:
        raise SystemExit(f"step failed: {step}")
print("### ALL STEPS DONE")
