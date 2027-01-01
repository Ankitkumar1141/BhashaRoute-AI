"""Offline inference for the exported local logistic regression model."""
import json
import sys
import re
from collections import Counter
from math import sqrt
from pathlib import Path

def features(text, kind):
    text = text.lower()
    if kind == "word":
        words = re.findall(r"(?u)\b\w\w+\b", text)
        yield from words
        yield from (" ".join(pair) for pair in zip(words, words[1:]))
    else:
        for token in text.split():
            padded = " " + token + " "
            for n in range(2, min(len(padded),5)+1):
                for i in range(len(padded)-n+1):
                    yield padded[i:i+n]

def predict(text, model):
    scores = model["bias"].copy()
    for kind, table in model["vectors"].items():
        counts = Counter(features(text,kind))
        pairs = [(count*table[f][0],table[f][1:]) for f,count in counts.items() if f in table]
        norm = sqrt(sum(v*v for v,_ in pairs))
        if norm == 0:
            continue
        for v,weights in pairs:
            for i,w in enumerate(weights):
                scores[i] += v*w/norm
    return model["labels"][scores.index(max(scores))]

if __name__ == "__main__":
    name = "expanded_weights.json" if "--expanded" in sys.argv else "local_weights.json"
    weights = json.loads(Path(__file__).with_name(name).read_text(encoding="utf8"))
    print(predict(input("Synthetic message: "), weights))
