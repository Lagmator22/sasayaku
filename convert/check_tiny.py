"""Compare an exported tiny IR with Sarvam's own code, and look for the MoE op.

    python convert/check_tiny.py work/tiny work/tiny-ir [CPU|GPU]
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import openvino as ov
import torch

source, ir = Path(sys.argv[1]), Path(sys.argv[2])
device = sys.argv[3] if len(sys.argv) > 3 else "CPU"
reference = torch.load(source / "reference.pt")
ids, want = reference["ids"].numpy(), reference["logits"].float().numpy()
core = ov.Core()
model = core.read_model(ir / "openvino_model.xml")
compiled = core.compile_model(model, device, {"INFERENCE_PRECISION_HINT": "f32"})


def run(request, tokens, past):
    n = tokens.shape[1]
    feed = {"input_ids": tokens,
            "attention_mask": np.ones((1, past + n), dtype=np.int64),
            "position_ids": np.arange(past, past + n)[None],
            "beam_idx": np.zeros(1, dtype=np.int32)}
    names = {name for i in compiled.inputs for name in i.names}
    return request.infer({k: v for k, v in feed.items() if k in names})[0].copy()


request = compiled.create_infer_request()
whole = run(request, ids, 0)
request.reset_state()
steps = np.concatenate([run(request, ids[:, :10], 0),
                        *(run(request, ids[:, i:i + 1], i)
                          for i in range(10, ids.shape[1]))], axis=1)
for name, got in (("whole prompt", whole), ("with KV cache", steps)):
    error = np.abs(got - want).max() / np.abs(want).max()
    same = (got.argmax(-1) == want.argmax(-1)).mean()
    print(f"{device} {name}: max relative error {error:.2e}, "
          f"same top token {same:.0%}")
kinds = Counter(op.get_rt_info()["layerType"].astype(str)
                if "layerType" in op.get_rt_info() else op.get_type_name()
                for op in compiled.get_runtime_model().get_ops())
print("MoE-related ops:", {k: v for k, v in kinds.items()
                           if any(w in k.lower() for w in ("moe", "gathermatmul", "gather_matmul"))}
      or "NONE")
print("all ops:", dict(kinds.most_common(14)))
