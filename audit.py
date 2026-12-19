"""Report aggregate data quality without printing message contents."""
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

def normalize(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split()).strip(".!?। ")

def audit(path):
    held = {normalize(json.loads(line)["input"]) for line in Path("questions.jsonl").read_text(encoding="utf8").splitlines()}
    labels = set(re.findall(r"\[(\w+)\]", Path("seed.txt").read_text(encoding="utf8")))
    seen = set()
    counts, flags = Counter(), Counter()
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        try:
            row = json.loads(line)
            if "messages" in row:
                msgs = row["messages"]
                user, answer = msgs[-2:]
                if user["role"] != "user" or answer["role"] != "assistant":
                    raise ValueError
                s, label = user["content"], answer["content"]
            else:
                s, label = row["prompt"], row["completion"]
            if not isinstance(s,str) or not s.strip() or label not in labels:
                raise ValueError
        except (KeyError, TypeError, IndexError, ValueError):
            flags["format_or_label"] += 1
            continue
        key = normalize(s)
        if key in seen:
            flags["repeat"] += 1
        if key in held:
            flags["test_overlap"] += 1
        if re.search(r"\d{3}|@|https?://|www\.|\b(?:my name is|mera naam|मेरा नाम)\b",s,re.I):
            flags["potential_identifier"] += 1
        seen.add(key)
        counts[label] += 1
    return dict(counts=counts,flags=flags,unique=len(seen),absent=sorted(labels-counts.keys()))

if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]),indent=2))
