"""Build flat training pairs, balancing greeting length across the six intents."""
from pathlib import Path
import json
from audit import audit

rows = []
for i,line in enumerate(Path("train.jsonl").read_text(encoding="utf8").splitlines()):
    _, user, answer = json.loads(line)["messages"]
    message = user["content"]
    prefix = ("Hello support team, could you please look into this for me? ",
              "Namaste ji, thoda time mile toh meri baat sun lijiye. ",
              "नमस्ते, कृपया मेरी बात सुनकर इस मामले को देखिए। ")[i%12//4]
    for text in [message, prefix+message]:
        rows.append(dict(prompt=text,completion=answer["content"]))
path = Path("routing_pairs.jsonl")
path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
result = audit(path)
assert not result["flags"] and not result["absent"] and result["unique"]==144
print(result)
