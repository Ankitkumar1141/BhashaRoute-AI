"""Local-only inference. The CPU baseline must be selected explicitly."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
WEIGHTS = "7f18b6f5a0f6e6896cd69e2c1d40df6210d7d79170fda1d9d5a98b3f99bf3425"
PROMPT = "b2cfc2c5c9a13df49e7fae7e9a9bbaa535371ddc7e98ae24a5de0259e564e6a7"
LABELS = frozenset("access duplicate recipient_missing refund review unauthorized".split())


def artifacts():
    folder = ROOT / "v2"
    path = folder / "adapter_model.safetensors"
    prompt = (folder / "prompt.txt").read_text(encoding="utf8").strip()
    config = json.loads((folder / "adapter_config.json").read_text(encoding="utf8"))
    if (config["revision"] != REVISION or config["base_model_name_or_path"] != "Qwen/Qwen3.5-2B"
            or config["r"] != 16 or config["lora_alpha"] != 32
            or hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS
            or hashlib.sha256(prompt.encode()).hexdigest() != PROMPT):
        raise RuntimeError("Unexpected v2 release files")
    return path, prompt


def merge(model, weights):
    import torch
    suffix = ".lora_A.weight"
    keys = sorted(k for k in weights if k.endswith(suffix))
    pairs = [(k, k.replace(".lora_A.", ".lora_B.")) for k in keys]
    if len(pairs) != 96 or {k for pair in pairs for k in pair} != set(weights):
        raise RuntimeError("Incomplete LoRA adapter")
    with torch.no_grad():
        for left, right in pairs:
            name = left.removeprefix("base_model.model.").removesuffix(suffix)
            layer = model.get_submodule(name).weight
            a, b = (weights[k].to(device=layer.device, dtype=torch.float32) for k in (left, right))
            delta = (b @ a) * 2
            if delta.shape != layer.shape or a.shape[0] != 16:
                raise RuntimeError("Adapter shape mismatch")
            result = (layer.float() + delta).to(layer.dtype)
            if not torch.isfinite(result).all():
                raise RuntimeError("Invalid merged weights")
            layer.copy_(result)


def load_model(backend):
    if backend == "baseline":
        from route import predict
        weights = json.loads((ROOT / "expanded_weights.json").read_text(encoding="utf8"))
        return lambda message: predict(message, weights)
    if backend != "v2":
        raise RuntimeError("Unknown backend")
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    adapter, prompt = artifacts()
    base = Path(os.environ["BASE_DIR"])
    if base.name != REVISION or not (base / "config.json").is_file():
        raise RuntimeError("Mount the pinned Qwen snapshot directory")
    if not torch.cuda.is_available():
        raise RuntimeError("The v2 deployment requires CUDA")
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(
        base, local_files_only=True, use_safetensors=True, dtype=torch.float16
    ).to("cuda:0").eval()
    merge(model, load_file(str(adapter)))

    @torch.inference_mode()
    def classify(message):
        if any(t in message for t in tok.all_special_tokens):
            return "review"
        text = tok.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": message}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tok(text, return_tensors="pt", add_special_tokens=False)
        if inputs.input_ids.shape[1] > 768:
            return "review"
        inputs = inputs.to("cuda:0")
        output = model.generate(**inputs, do_sample=False, max_new_tokens=12,
                                pad_token_id=tok.pad_token_id)
        return tok.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    return classify
