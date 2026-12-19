"""Test response stability under label-neutral extra context."""
import json
import sys
from pathlib import Path
from statistics import median
from collections import defaultdict
from route import predict

weights = json.loads(Path("expanded_weights.json" if "--expanded" in sys.argv else "local_weights.json").read_text(encoding="utf8"))
stats = defaultdict(list)
for line in Path("train.jsonl").read_text(encoding="utf8").splitlines():
    _,user,answer = json.loads(line)["messages"]
    stats[answer["content"]].append(user["content"])
for label, rows in stats.items():
    print(label, len(rows), sum(any('\u0900' <= c <= '\u097f' for c in s) for s in rows),median(map(len,rows)))

examples = []
for line in Path("test.txt").read_text(encoding="utf8").splitlines():
    if line.startswith("["):
        label = line[1:-1]
    elif line.strip():
        examples.append((line,label))
for prefix in ["", "Hello, I am writing to you today regarding the following issue. ",
               "Namaste, mujhe aapse is baare mein baat karni thi. ",
               "नमस्ते, मैं इस बारे में आपसे बात करना चाहता हूँ। "]:
    changes = correct = 0
    for text,label in examples:
        baseline = predict(text,weights)
        changed = predict(prefix + text,weights)
        changes += baseline != changed
        correct += changed == label
    print("added chars",len(prefix),"correct",correct,"changed",changes,"total",len(examples))
