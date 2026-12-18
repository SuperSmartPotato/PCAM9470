from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parents[1]
data=np.load(root/"data"/"processed"/"mix.npz")
predictions=np.load(root/"results"/"pred.npz")
mask=~data["is_reference"]
assert int(mask.sum())==4494
assert np.array_equal(data["labels"][mask],predictions["y_true"])
correct=int(np.sum(predictions["y_true"]==predictions["y_pred"]))
total=len(predictions["y_true"])
result={"correct":correct,"total":total,"accuracy_percent":100.0*correct/total,"reference_spectra_excluded":int(data["is_reference"].sum())}
print(json.dumps(result,indent=2))
