"""Export sarvamai/sarvam-30b (model_type sarvam_moe) to OpenVINO.

optimum-intel 2.4 has no sarvam_moe export, and the transformers release that
knows the architecture is newer than optimum-intel accepts. Sarvam-30B is
GLM-4-MoE with other weight names, one fused query/key/value matrix and rotary
positions over the whole head, so this file

  1. `prepare`: renames and stacks the weights into fp16 files, one source
     shard at a time, so 128 GB of F32 never has to be on disk or in memory;
  2. `export`: maps those files into a GLM-4-MoE model, traces it, and
     compresses the weights with NNCF.

    python convert/sarvam_moe_ov.py prepare sarvamai/sarvam-30b work/fp16
    python convert/sarvam_moe_ov.py export work/fp16 work/ir --weights int4
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REVISION = "c4565384b0c451d85d6edc1ec799d960210f97b7"   # of sarvamai/sarvam-30b
SIDE_FILES = ("config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "special_tokens_map.json",
              "chat_template.jinja")
EXPERT = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
                    r"(gate|up|down)_proj\.weight$")
RENAMES = (("model.word_embeddings.", "model.embed_tokens."),
           (".attention.dense.", ".self_attn.o_proj."),
           (".attention.query_layernorm.", ".self_attn.q_norm."),
           (".attention.key_layernorm.", ".self_attn.k_norm."),
           (".mlp.gate.expert_bias", ".mlp.gate.e_score_correction_bias"))
KEEP_FP32 = (".mlp.gate.",)      # the router: Sarvam computes it in fp32
# Holds every bf16 value of normal size exactly, and is what the IR stores.
HALF = torch.float16


# --- 1. prepare --------------------------------------------------------------

def convert_tensor(name: str, tensor: torch.Tensor, config: dict):
    """Yield (new name, tensor) for one tensor that is not an expert."""
    if name.endswith(".attention.query_key_value.weight"):
        heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
        parts = tensor.split([n * config["head_dim"] for n in (heads, kv, kv)])
        prefix = name.replace(".attention.query_key_value.weight", ".self_attn.")
        for key, part in zip("qkv", parts):
            yield f"{prefix}{key}_proj.weight", part
        return
    for old, new in RENAMES:
        name = name.replace(old, new)
    yield name, tensor


def prepare(source: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    local = Path(source) if Path(source).is_dir() else None

    def fetch(name: str) -> Path:
        if local:
            return local / name
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(source, name, revision=REVISION,
                                    local_dir=out / "download"))

    for name in SIDE_FILES:
        try:
            shutil.copy(fetch(name), out / name)
        except Exception as exc:        # not every file exists everywhere
            print(f"skipped {name}: {type(exc).__name__}")
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    try:
        index = json.loads(fetch("model.safetensors.index.json")
                           .read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(index.values()))
    except Exception:
        shards = ["model.safetensors"]

    experts = defaultdict(dict)         # (layer, kind) -> {expert: tensor}
    written = 0
    for number, shard in enumerate(shards, 1):
        path = fetch(shard)
        ready = {}
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                found = EXPERT.match(name)
                if found:
                    layer, expert, kind = found.groups()
                    group = experts[int(layer), kind]
                    group[int(expert)] = tensor.to(HALF)
                    if len(group) == config["num_experts"]:
                        stacked = torch.stack([group[i] for i in range(len(group))])
                        ready[f"model.layers.{layer}.mlp.experts.{kind}"] = stacked
                        del experts[int(layer), kind]
                    continue
                for new, part in convert_tensor(name, tensor, config):
                    keep = any(k in new for k in KEEP_FP32)
                    ready[new] = (part.float() if keep else
                                  part.to(HALF)).contiguous().clone()
        if ready:
            save_file(ready, out / f"part-{number:03}.safetensors")
            written += len(ready)
        if not local:
            path.unlink()
        print(f"{number}/{len(shards)} {shard}: {len(ready)} tensors", flush=True)
    if experts:
        raise RuntimeError(f"incomplete experts: {sorted(experts)[:5]}")
    print(f"prepared {written} tensors in {out}")


# --- 2. export ---------------------------------------------------------------

def register() -> None:
    """Teach transformers and optimum-intel the sarvam_moe model type."""
    import torch.nn.functional as F
    from optimum.exporters.openvino.model_configs import Qwen3MoEOpenVINOConfig
    from optimum.exporters.openvino.model_patcher import (
        OVDecoderModelPatcher, lfm2_moe_experts_forward)
    from optimum.exporters.tasks import TasksManager
    from transformers import (AutoConfig, AutoModelForCausalLM, Glm4MoeConfig,
                              Glm4MoeForCausalLM)
    from transformers.models.glm4_moe import modeling_glm4_moe as glm

    class SarvamMoEConfig(Glm4MoeConfig):
        model_type = "sarvam_moe"
        attribute_map = {**Glm4MoeConfig.attribute_map,
                         "num_experts": "n_routed_experts",
                         "num_shared_experts": "n_shared_experts",
                         "use_qkv_bias": "attention_bias"}

        def __post_init__(self, **kwargs):
            kwargs.setdefault("partial_rotary_factor", 1.0)
            super().__post_init__(**kwargs)

    class SarvamMoEForCausalLM(Glm4MoeForCausalLM):
        config_class = SarvamMoEConfig

    AutoConfig.register("sarvam_moe", SarvamMoEConfig, exist_ok=True)
    AutoModelForCausalLM.register(SarvamMoEConfig, SarvamMoEForCausalLM,
                                  exist_ok=True)

    def router_forward(self, hidden_states):
        """GLM's router for one expert group: the group mask does nothing
        then, and without it OpenVINO recognises the mixture of experts."""
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        logits = F.linear(hidden_states.float(), self.weight.float())
        scores = logits.sigmoid()
        chosen = torch.topk(scores + self.e_score_correction_bias.float(),
                            k=self.top_k, dim=-1, sorted=False)[1]
        weights = scores.gather(1, chosen)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, chosen

    class Patcher(OVDecoderModelPatcher):
        def __enter__(self):
            super().__enter__()
            self._saved = (glm.Glm4MoeExperts.forward,
                           glm.Glm4MoeTopkRouter.forward)
            glm.Glm4MoeExperts.forward = lfm2_moe_experts_forward
            glm.Glm4MoeTopkRouter.forward = router_forward
            for module in self._model.modules():
                if hasattr(module, "ov_gate_proj"):
                    # The mark OpenVINO's 16-bit helper skips. Without it every
                    # expert is copied to fp32, twice: 2.4x the model in memory.
                    module._openvino_module_extension_patch_orig_forward = module.forward

        def __exit__(self, *exc):
            super().__exit__(*exc)
            (glm.Glm4MoeExperts.forward,
             glm.Glm4MoeTopkRouter.forward) = self._saved

    register_task = TasksManager.create_register("openvino",
                                                 overwrite_existing=True)

    @register_task("sarvam_moe", "text-generation", "text-generation-with-past",
                   library_name="transformers")
    class SarvamMoEOpenVINOConfig(Qwen3MoEOpenVINOConfig):
        MIN_TRANSFORMERS_VERSION = "5.7"
        MAX_TRANSFORMERS_VERSION = None
        _MODEL_PATCHER = Patcher


def load_model(prepared: Path):
    """The model with its weights mapped from disk, not read into memory."""
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.glm4_moe.modeling_glm4_moe import (
        Glm4MoeRotaryEmbedding)
    raw = json.loads((prepared / "config.json").read_text(encoding="utf-8"))
    if raw.get("n_group", 1) != 1 or not raw.get("norm_topk_prob", True):
        raise ValueError("only n_group 1 with normalised weights is supported")
    raw = {k: v for k, v in raw.items()
           if k not in ("auto_map", "architectures", "attn_implementation")}
    config = AutoConfig.for_model(**{**raw, "num_mtp_layers": 0})
    assert config.rope_parameters["rope_theta"] == raw["rope_theta"]
    assert config.rope_parameters.get("partial_rotary_factor", 1.0) == 1.0
    assert config.n_routed_experts == raw["num_experts"]
    assert config.use_qk_norm == raw["use_qk_norm"]

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=HALF)
    model.model.rotary_emb = Glm4MoeRotaryEmbedding(config)

    loaded = 0
    for part in sorted(prepared.glob("part-*.safetensors")):
        with safe_open(part, framework="pt") as f:
            for name in f.keys():
                tensor = f.get_tensor(name)
                owner, _, leaf = name.rpartition(".")
                module = model.get_submodule(owner)
                if owner.endswith(".experts"):
                    # gate and up stay apart (see lfm2_moe_experts_forward)
                    leaf = {"gate": "ov_gate_proj", "up": "ov_up_proj",
                            "down": "down_proj"}[leaf]
                    if leaf == "down_proj":
                        assert module.down_proj.shape == tensor.shape
                    else:
                        fused = module.gate_up_proj_shape = getattr(
                            module, "gate_up_proj_shape", None) or module.gate_up_proj.shape
                        assert tensor.shape == (fused[0], fused[1] // 2, fused[2])
                else:
                    assert getattr(module, leaf).shape == tensor.shape, name
                if leaf in module._buffers:
                    module._buffers[leaf] = tensor
                else:
                    module.register_parameter(leaf, torch.nn.Parameter(
                        tensor, requires_grad=False))
                loaded += 1
    for module in model.modules():
        if hasattr(module, "ov_gate_proj"):
            del module.gate_up_proj
    missing = [n for n, t in (*model.named_parameters(), *model.named_buffers())
               if t.is_meta]
    if missing:
        raise RuntimeError(f"{len(missing)} weights missing: {missing[:5]}")
    print(f"mapped {loaded} tensors")
    return model.eval()


PROMPTS = ("भारत की राजधानी क्या है? एक वाक्य में बताइए।",
           "Write one short sentence reminding me to pay the electricity bill.",
           "தண்ணீர் குடிக்க எனக்கு ஒரு வரியில் நினைவூட்டு.")


def reference(prepared: Path, out: Path, tokens: int) -> None:
    """What the original 16-bit weights answer, to compare the 4-bit IR with."""
    from transformers import AutoTokenizer
    from transformers.models.glm4_moe import modeling_glm4_moe as glm

    def only_chosen_experts(self, x, chosen, weights):
        """Reads just the experts in use, so the rest stay on disk."""
        out = torch.zeros_like(x)
        for expert in chosen.unique().tolist():
            token, slot = torch.where(chosen == expert)
            y = x[token]
            y = self.act_fn(y @ self.ov_gate_proj[expert].T) * (y @ self.ov_up_proj[expert].T)
            y = (y @ self.down_proj[expert].T) * weights[token, slot, None]
            out.index_add_(0, token, y.to(out.dtype))
        return out

    register()
    glm.Glm4MoeExperts.forward = only_chosen_experts
    model = load_model(prepared)
    known = prepared / "reference_ids.pt"       # the tiny check's input
    if known.exists():
        ids = torch.load(known)
        with torch.no_grad():
            torch.save(model(input_ids=ids, use_cache=False).logits.float(), out)
        return
    tokenizer = AutoTokenizer.from_pretrained(prepared)
    results = []
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
        with torch.no_grad():
            full = model.generate(ids, attention_mask=torch.ones_like(ids),
                                  max_new_tokens=tokens, do_sample=False,
                                  eos_token_id=26, pad_token_id=0)
            logits = model(input_ids=full, use_cache=False).logits.float()
        answer = tokenizer.decode(full[0, ids.shape[1]:], skip_special_tokens=True)
        print(f"ORIGINAL {prompt}\n      -> {answer}", flush=True)
        results.append({"prompt": prompt, "text": text, "ids": full,
                        "prompt_length": ids.shape[1], "answer": answer,
                        "logits": logits.half()})
    torch.save(results, out)


def compare(ir: Path, saved: Path, device: str) -> None:
    """The IR on the original's own token sequences, and its own answers."""
    import numpy as np
    import openvino as ov
    import openvino_genai
    results = torch.load(saved)
    compiled = ov.Core().compile_model(ir / "openvino_model.xml", device)
    request = compiled.create_infer_request()
    names = {n for i in compiled.inputs for n in i.names}
    same = total = 0
    for item in results:
        ids = item["ids"].numpy()
        request.reset_state()
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids),
                "position_ids": np.arange(ids.shape[1])[None],
                "beam_idx": np.zeros(1, dtype=np.int32)}
        got = request.infer({k: v for k, v in feed.items() if k in names})[0]
        want = item["logits"].float().numpy()
        agree = got.argmax(-1) == want.argmax(-1)
        same, total = same + int(agree.sum()), total + agree.size
    print(f"{device}: same next token as the original on {same}/{total} "
          f"positions ({same / total:.1%})", flush=True)
    del request, compiled
    pipe = openvino_genai.LLMPipeline(ir, device)
    for item in results:
        config = pipe.get_generation_config()
        config.max_new_tokens = item["ids"].shape[1] - item["prompt_length"]
        config.do_sample = False
        config.apply_chat_template = False
        print(f"4-BIT    {item['prompt']}\n      -> {pipe.generate(item['text'], config)}",
              flush=True)


def export(prepared: Path, out: Path, weights: str, group_size: int,
           free_disk: bool = False) -> None:
    import nncf
    import openvino as ov
    from optimum.exporters.openvino.convert import export_from_model
    from openvino_tokenizers import convert_tokenizer
    from transformers import AutoTokenizer
    register()
    model = load_model(prepared)
    raw = out if weights == "fp16" else out.with_name(out.name + "-fp16")
    export_from_model(model, raw, task="text-generation-with-past",
                      stateful=True, patch_16bit_model=True)
    del model
    if free_disk:
        for part in prepared.glob("part-*.safetensors"):
            part.unlink()
    if weights == "int4":
        # Read back from disk: NNCF then maps the big constants as it goes.
        out.mkdir(parents=True, exist_ok=True)
        ir = ov.Core().read_model(raw / "openvino_model.xml")
        ir = nncf.compress_weights(ir, mode=nncf.CompressWeightsMode.INT4_ASYM,
                                   group_size=group_size, ratio=1.0)
        ov.save_model(ir, out / "openvino_model.xml", compress_to_fp16=False)
    for name in SIDE_FILES:
        if (prepared / name).exists():
            shutil.copy(prepared / name, out / name)
    shutil.copy(Path(__file__).with_name("chat_template.jinja"), out)
    if (prepared / "tokenizer.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(prepared)
        encoder, decoder = convert_tokenizer(tokenizer, with_detokenizer=True)
        ov.save_model(encoder, out / "openvino_tokenizer.xml")
        ov.save_model(decoder, out / "openvino_detokenizer.xml")
    size = sum(f.stat().st_size for f in out.iterdir()) / 1e9
    print(f"exported {weights} to {out}: {size:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    step = steps.add_parser("prepare")
    step.add_argument("source"), step.add_argument("out", type=Path)
    step = steps.add_parser("export")
    step.add_argument("prepared", type=Path), step.add_argument("out", type=Path)
    step.add_argument("--weights", choices=("int4", "fp16"), default="int4")
    step.add_argument("--group-size", type=int, default=128)
    step.add_argument("--free-disk", action="store_true",
                      help="delete the prepared weights once they are traced")
    step = steps.add_parser("reference")
    step.add_argument("prepared", type=Path), step.add_argument("out", type=Path)
    step.add_argument("--tokens", type=int, default=32)
    step = steps.add_parser("compare")
    step.add_argument("ir", type=Path), step.add_argument("saved", type=Path)
    step.add_argument("--device", default="CPU")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.source, args.out)
    elif args.step == "export":
        export(args.prepared, args.out, args.weights, args.group_size,
               args.free_disk)
    elif args.step == "reference":
        reference(args.prepared, args.out, args.tokens)
    else:
        compare(args.ir, args.saved, args.device)
