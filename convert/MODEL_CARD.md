---
license: apache-2.0
base_model: sarvamai/sarvam-30b
base_model_relation: quantized
pipeline_tag: text-generation
library_name: openvino
language: [en, hi, bn, ta, te, mr, gu, kn, ml, pa, or]
tags: [openvino, openvino-genai, nncf, int4, moe, sarvam_moe]
---

# Sarvam-30B, INT4, OpenVINO

[sarvamai/sarvam-30b](https://huggingface.co/sarvamai/sarvam-30b) by Sarvam AI,
converted to OpenVINO IR with 4-bit weights (17.8 GB, from 128.6 GB). This is an
unofficial conversion; all credit for the model goes to Sarvam AI.

## Quality check

Compared with the original 16-bit weights on three short prompts (Hindi,
English, Tamil), 32 generated tokens each, on the original's own text:

| | |
|---|---|
| Same next token in the answers | 92 of 96 |
| Original's choice of top 5 contains the 4-bit choice | 96 of 96 |

This is a small sanity check, not a benchmark. No standard evaluations were run.

## Use

```python
import openvino_genai as ov_genai

pipe = ov_genai.LLMPipeline("sarvam-30b-int4-ov", "CPU")
print(pipe.generate("भारत की राजधानी क्या है?", max_new_tokens=300))
```

Needs `openvino-genai` 2026.5.1 and about 20 GB of free memory.

## How it was made

- Revision `c4565384b0c451d85d6edc1ec799d960210f97b7` of the original.
- NNCF `INT4_ASYM`, group size 128; embeddings and output layer are INT8. No
  calibration data.
- `optimum-intel` 2.4.1 has no `sarvam_moe` export, so a custom one was used. On
  a tiny random model it matches Sarvam's own code to about 1e-6.
- The chat template differs from the original in three places, because OpenVINO
  GenAI 2026.5.1 cannot parse it: `tojson` has no arguments, one `endswith` is an
  `in` test, and `enable_thinking=False` opens the reply with
  `<think></think>`, since the `<|nothink|>` tag alone did not stop the
  reasoning in our tests.
- Known limit: OpenVINO GenAI's own template engine writes earlier tool calls as
  JSON instead of Sarvam's format. Render multi-turn tool prompts with Jinja2.
