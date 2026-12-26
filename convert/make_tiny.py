"""A tiny random Sarvam-MoE checkpoint and its outputs, from Sarvam's OWN code.

Run with transformers 4.57.2, the version Sarvam's code was written for:
    python convert/make_tiny.py work/tiny
"""
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM

out = Path(sys.argv[1])
# This runs code from the Hub, so it is pinned to the revision that was read.
REVISION = "c4565384b0c451d85d6edc1ec799d960210f97b7"
code = snapshot_download("sarvamai/sarvam-30b", revision=REVISION, allow_patterns=[
    "*.py", "config.json", "generation_config.json", "token*.json",
    "special_tokens_map.json", "chat_template.jinja"])
config = AutoConfig.from_pretrained(code, trust_remote_code=True)
for key, value in dict(hidden_size=256, intermediate_size=512, num_hidden_layers=3,
                       num_attention_heads=8, num_key_value_heads=2, head_dim=32,
                       moe_intermediate_size=128, num_experts=32,
                       moe_shared_expert_intermediate_size=128,
                       initializer_range=0.05).items():
    setattr(config, key, value)
config._attn_implementation = "eager"
torch.manual_seed(0)
model = AutoModelForCausalLM.from_config(config, trust_remote_code=True).float().eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.endswith("expert_bias"):
            p.copy_(torch.randn_like(p) * 0.05)
        elif p.dim() > 1:
            p.normal_(0, 0.05)
        p.copy_(p.to(torch.bfloat16).float())     # what `prepare` keeps
ids = torch.randint(10, 200000, (1, 24))
with torch.no_grad():
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   use_cache=False).logits
model.save_pretrained(out)
for f in Path(code).glob("*"):
    if f.suffix in (".json", ".jinja") and f.name != "config.json":
        (out / f.name).write_bytes(f.read_bytes())
torch.save({"ids": ids, "logits": logits}, out / "reference.pt")
print("tiny checkpoint", sum(p.numel() for p in model.parameters()) / 1e6, "M")
