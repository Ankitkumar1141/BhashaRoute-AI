"""Evaluate frozen local weights on separate synthetic stress cases."""
import json
from pathlib import Path
from audit import normalize
from route import predict
from sklearn.metrics import classification_report

training = {normalize(json.loads(line)["prompt"]) for line in Path("bhasharoute.jsonl").read_text(encoding="utf8").splitlines()}
seen = training | {normalize(json.loads(line)["input"]) for line in Path("questions.jsonl").read_text(encoding="utf8").splitlines()}
cases = []
for line in Path("challenge.txt").read_text(encoding="utf8").splitlines():
    if line.startswith("["):
        label = line[1:-1]
    elif line.strip():
        assert normalize(line) not in seen
        seen.add(normalize(line))
        cases.append((line,label))
result = {}
for version in ("local","expanded"):
    weights = json.loads(Path(version+"_weights.json").read_text(encoding="utf8"))
    pred = [predict(s, weights) for s,_ in cases]
    gold = [y for _,y in cases]
    report = classification_report(gold,pred,output_dict=True,zero_division=0)
    result[version] = dict(report=report, misses=[i for i,p in enumerate(pred) if p!=gold[i]])
    print(version,len(cases)-len(result[version]["misses"]),len(cases),report["macro avg"]["f1-score"],report["unauthorized"]["recall"])
Path("challenge_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf8")
