"""Package an explicit file list with no local paths or account metadata."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

files = """README.md MODEL_CARD.md requirements.txt train.py route.py probe.py
audit.py flat.py expand.py challenge.py seed.txt test.txt challenge.txt
train.jsonl questions.jsonl routing_pairs.jsonl bhasharoute.jsonl
local_weights.json expanded_weights.json metrics.json challenge_metrics.json
evaluate.py evaluation_inputs.jsonl""".split()
archive = Path("BhashaRoute-local.zip")
with ZipFile(archive,"w") as z:
    for name in files:
        contents = Path(name).read_bytes()
        assert b":\\" not in contents and b"/Users/" not in contents
        z.writestr(ZipInfo(name),contents,compress_type=ZIP_DEFLATED)
with ZipFile(archive) as z:
    assert z.testzip() is None and z.namelist()==files
    assert all(z.read(name)==Path(name).read_bytes() for name in files)
print(len(files),"verified files",archive.stat().st_size,"bytes")
