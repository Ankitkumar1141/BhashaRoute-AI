"""Prepare label-free requests and compare exact-label outputs, without exporting raw predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from sklearn.metrics import f1_score
from route import predict
from audit import normalize

LABELS = "access duplicate recipient_missing refund review unauthorized".split()
SYSTEM = json.loads(Path("questions.jsonl").read_text(encoding="utf8").splitlines()[0])["system"]

def cases():
    seen = {normalize(json.loads(s)["prompt"]) for s in Path("bhasharoute.jsonl").read_text(encoding="utf8").splitlines()}
    records = []
    for split, filename in [("dev","test.txt"),("stress","challenge.txt")]:
        for line in Path(filename).read_text(encoding="utf8").splitlines():
            if line.startswith("["):
                label = line[1:-1]
            elif line.strip():
                key = normalize(line)
                if key in seen or label not in LABELS:
                    raise ValueError("Overlapping or invalid evaluation data")
                seen.add(key)
                records.append(dict(id=len(records),split=split,input=line,expected=label))
    if Counter(r["split"] for r in records) != {"dev":24,"stress":36}:
        raise ValueError("Unexpected evaluation split")
    return records

def load_answers(file, rows):
    if file in ("local","expanded"):
        model = json.loads(Path(file+"_weights.json").read_text(encoding="utf8"))
        return [predict(r["input"],model) for r in rows]
    answers = {}
    for s in Path(file).read_text(encoding="utf-8-sig").splitlines():
        item = json.loads(s)
        i,answer = item["id"], item["prediction"]
        if type(i) is not int or i in answers or not isinstance(answer,str):
            raise ValueError("Invalid or duplicate prediction")
        answers[i] = answer.strip() if answer.strip() in LABELS else "invalid"
    if set(answers) != {r["id"] for r in rows}:
        raise ValueError("Predictions must cover exactly the evaluation IDs")
    return [answers[r["id"]] for r in rows]

def compare(rows,first,second):
    out = []
    for r,a,b in zip(rows,load_answers(first,rows),load_answers(second,rows),strict=True):
        out.append(dict(**r,base=a,candidate=b))
    return out

def stats(rows):
    result = {}
    for split in ["dev","stress"]:
        part = [r for r in rows if r["split"]==split]
        gold = [r["expected"] for r in part]
        result[split] = {}
        for col in ["base","candidate"]:
            pred = [r[col] for r in part]
            hits = sum(a==b for a,b in zip(gold,pred))
            recall = sum(a==b=="unauthorized" for a,b in zip(gold,pred))/gold.count("unauthorized")
            result[split][col] = dict(correct=hits,total=len(part),accuracy=hits/len(part),
                macro_f1=f1_score(gold,pred,labels=LABELS,average="macro",zero_division=0),
                unauthorized_recall=recall,invalid=pred.count("invalid"))
    return result

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",default="local")
    parser.add_argument("--candidate",default="expanded")
    args = parser.parse_args()
    data = cases()
    Path("evaluation_inputs.jsonl").write_text("".join(json.dumps(dict(id=r["id"],system=SYSTEM,input=r["input"]),ensure_ascii=False)+"\n" for r in data),encoding="utf8")
    print(json.dumps(stats(compare(data,args.base,args.candidate)),indent=2))
