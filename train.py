from pathlib import Path
import json
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import FeatureUnion

def load(name):
    rows = []
    for line in Path(name).read_text(encoding="utf8").splitlines():
        if line.startswith("["):
            label = line[1:-1]
        elif line.strip():
            rows.append((line.strip(), label))
    return zip(*rows)

x, y = load("seed.txt")
test, gold = load("test.txt")
assert len(set(x + test)) == len(x + test)
assert set(y) == set(gold)
prompt = ("Classify a banking message. Use recipient_missing for a debit with no recipient credit, "
          "duplicate for repeated charges, refund for missing refunds or reversals, "
          "unauthorized for disowned activity, access for login problems, review for unclear or other requests. "
          "Prioritize unauthorized activity. Return only the label.")
def save(name, rows):
    Path(name).write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows), encoding="utf8")

save("train.jsonl", ({"messages":[{"role":"system","content":prompt},
                                {"role":"user","content":s},
                                {"role":"assistant","content":l}]} for s,l in zip(x,y)))
save("questions.jsonl", ({"id":i,"system":prompt,"input":s} for i,s in enumerate(test)))
results = {}
def score(name, pred):
    report = classification_report(gold,pred,labels=sorted(set(y)),output_dict=True,zero_division=0)
    results[name] = dict(accuracy=sum(a==b for a,b in zip(gold,pred))/len(gold),
                         macro_f1=report["macro avg"]["f1-score"], report=report,
                         errors=[dict(text=s,expected=a,predicted=b) for s,a,b in zip(test,gold,pred) if a!=b])
    print(name, results[name]["accuracy"], results[name]["macro_f1"])

word = TfidfVectorizer()
mixed = FeatureUnion([("word",TfidfVectorizer(ngram_range=(1,2))),
                      ("char",TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5)))])
for name,features in [("word",word),("mixed",mixed)]:
    model = make_pipeline(features,LogisticRegression(C=5, max_iter=500)).fit(x,y)
    score(name,model.predict(test).tolist())
from route import predict
def write_weights(filename,inputs):
    clf = model[-1]
    export = dict(labels=clf.classes_.tolist(),bias=clf.intercept_.tolist(),vectors={})
    offset = 0
    for kind,tf in mixed.transformer_list:
        idf = tf.idf_
        export["vectors"][kind] = {term:[float(idf[i]),*clf.coef_[:,offset+i].tolist()]
                                  for term,i in tf.vocabulary_.items()}
        offset += len(idf)
    assert [predict(s, export) for s in inputs] == model.predict(inputs).tolist()
    Path(filename).write_text(json.dumps(export, ensure_ascii=False),encoding="utf8")
write_weights("local_weights.json",x+test)
if Path("bhasharoute.jsonl").exists():
    from audit import audit
    quality = audit("bhasharoute.jsonl")
    assert not quality["flags"] and not quality["absent"]
    full = [json.loads(s) for s in Path("bhasharoute.jsonl").read_text(encoding="utf8").splitlines()]
    inputs = [row["prompt"] for row in full]
    model.fit(inputs,[row["completion"] for row in full])
    score("expanded",model.predict(test).tolist())
    write_weights("expanded_weights.json",inputs+list(test))
if len(sys.argv)>1:
    rows = [json.loads(s) for s in Path(sys.argv[1]).read_text(encoding="utf8").splitlines()]
    answers = {r["id"]:r["prediction"].strip() for r in rows}
    assert len(rows)==len(test) and set(answers)==set(range(len(test)))
    score("external",[answers[i] for i in range(len(test))])
Path("metrics.json").write_text(json.dumps(results,ensure_ascii=False,indent=2), encoding="utf8")
