"""Continue BhashaRoute LoRA on a CUDA GPU. Inputs are fictional."""
import json, hashlib, random, torch
from pathlib import Path
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForImageTextToText
from torch.nn import functional as F

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def fit(adapter_id, training, prompt):
    torch.manual_seed(2026)
    assert torch.cuda.is_available()
    print("GPU", torch.cuda.get_device_name(), flush=True)
    base = "Qwen/Qwen3.5-2B"
    rev = "15852e8c16360a2fea060d615a32b45270f8a8fc"
    adir = Path(snapshot_download(adapter_id, revision="dd9e0161a1b2e5418d2b6de01a410d3016071425",
                                  allow_patterns=["adapter_config.json","adapter_model.safetensors"]))
    src = adir / "adapter_model.safetensors"
    assert digest(src) == "780e9434848291c430a14c4d072f76d733896ab8adda934b9e166794cfb42f3a"
    bdir = snapshot_download(base, revision=rev, allow_patterns=["*.json","*.safetensors","*.jinja","*.txt"])
    tok = AutoTokenizer.from_pretrained(bdir, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(bdir, dtype=torch.float16, device_map={"":0}).eval()
    model.requires_grad_(False)
    labels = "access duplicate recipient_missing refund review unauthorized".split()
    params = load_file(str(src))
    assert len(params)==192
    def apply_pair(a,b):
        def hook(module, inputs, output):
            return output + (2*F.linear(F.linear(inputs[0].float(),a),b)).to(output.dtype)
        return hook
    handles = []
    for k in sorted(params):
        if k.endswith(".lora_A.weight"):
            path = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            j = k.replace(".lora_A.", ".lora_B.")
            layer = model.get_submodule(path)
            for name in (k,j):
                params[name] = torch.nn.Parameter(params[name].cuda().float())
            handles.append(layer.register_forward_hook(apply_pair(params[k],params[j])))
    assert len(handles)==96
    def chat(message, system):
        return tok.apply_chat_template([dict(role="system",content=system),dict(role="user",content=message)],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("LOADED",flush=True)

    opt = torch.optim.AdamW(list(params.values()),lr=0.00004,weight_decay=0)
    data = list(training)
    rng = random.Random(2026)
    for epoch in range(1):
        rng.shuffle(data)
        for pos in range(0,len(data),6):
            batch = data[pos:pos+6]
            tokens, lengths = [], []
            for text,index in batch:
                prefix = tok.encode(chat(text,prompt),add_special_tokens=False)
                suffix = tok.encode(labels[index],add_special_tokens=False)+[tok.eos_token_id]
                tokens.append(prefix+suffix)
                lengths.append(len(suffix))
            x = tok.pad({"input_ids":tokens},padding=True,return_tensors="pt").to("cuda")
            n = max(lengths)
            targets = x.input_ids[:,-n:].clone()
            for i,l in enumerate(lengths):
                targets[i,:n-l] = -100
            opt.zero_grad(set_to_none=True)
            logits = model(**x,use_cache=False,logits_to_keep=n+1).logits[:,:-1].float()
            loss = F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
            if pos%60==0:
                print("STEP",epoch,pos,round(loss.item(),4),flush=True)
    out = Path("private/retrained-v2")
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((adir/"adapter_config.json").read_text())
    cfg.update(base_model_name_or_path=base,revision=rev)
    (out/"adapter_config.json").write_text(json.dumps(cfg,indent=2))
    (out/"prompt.txt").write_text(prompt+"\n")
    dest = out/"adapter_model.safetensors"
    save_file({k:v.detach().cpu().half() for k,v in params.items()},str(dest),metadata={"format":"pt"})
    for handle in handles:
        handle.remove()

    print("Saved adapter",digest(dest))


if __name__ == "__main__":
    import sys
    from audit import normalize
    labels = "access duplicate recipient_missing refund review unauthorized".split()
    records = [json.loads(s) for s in Path("v2/targeted.jsonl").read_text(encoding="utf8").splitlines()]
    examples = [(r["prompt"],labels.index(r["completion"])) for r in records]
    for line in Path("train.jsonl").read_text(encoding="utf8").splitlines():
        turns = json.loads(line)["messages"]
        examples.append((turns[1]["content"],labels.index(turns[2]["content"])))
    assert len(records)==144 and len(examples)==216
    assert len({normalize(t) for t,_ in examples})==216
    fit(sys.argv[1],examples,Path("v2/prompt.txt").read_text(encoding="utf8").strip())
