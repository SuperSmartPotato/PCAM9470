from pathlib import Path
import csv
import hashlib
import re
import numpy as np

root=Path(__file__).resolve().parents[1]
allpure=np.load(root/"data"/"processed"/"pure.npz")
selected=np.load(root/"data"/"processed"/"purepcam.npz")
mixture=np.load(root/"data"/"processed"/"mix.npz")
augmented=np.load(root/"data"/"augmented"/"pcam.npz")
predictions=np.load(root/"results"/"pred.npz")
wastewater=np.load(root/"data"/"processed"/"waste.npz")
assert allpure["spectra"].shape==(2224,1500)
assert int(allpure["used_for_PCAM_94_70"].sum())==2000
order=allpure["pcam_selected_index"]
recovered=np.empty_like(selected["spectra"])
recovered[order[order>=0]]=allpure["spectra"][order>=0]
assert np.allclose(recovered,selected["spectra"],atol=1e-7,rtol=0)
assert selected["spectra"].shape==(2000,1500)
assert mixture["spectra"].shape==(4504,1500)
assert int(mixture["is_reference"].sum())==10
assert augmented["spectra"].shape==(12000,1500)
assert predictions["y_true"].shape==(4494,)
assert int(np.sum(predictions["y_true"]==predictions["y_pred"]))==4256
assert wastewater["spectra"].shape==(900,1500)
assert int(np.sum(wastewater["true_labels"]==wastewater["reported_predictions"]))==888
expected={"pure.csv":2224,"purepcam.csv":2000,"mix.csv":4504,"refs.csv":10,"folds.csv":4494,"waste.csv":900}
for name,count in expected.items():
    with (root/"data"/"metadata"/name).open("r",encoding="utf-8-sig",newline="") as stream:
        assert sum(1 for row in csv.DictReader(stream))==count
valid=re.compile(r"^[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?$")
for path in root.rglob("*"):
    if ".git" in path.parts:
        continue
    assert valid.fullmatch(path.name),path
    if path.is_file():
        assert path.stat().st_size<100*1024*1024
        if path.suffix.lower()==".py":
            text=path.read_text(encoding="utf-8-sig")
            assert chr(35) not in text
manifest=root/"manifest.csv"
with manifest.open("r",encoding="utf-8-sig",newline="") as stream:
    rows=list(csv.DictReader(stream))
for row in rows:
    path=root/row["path"]
    assert path.stat().st_size==int(row["bytes"])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row["sha256"]
print("Release verification passed")

