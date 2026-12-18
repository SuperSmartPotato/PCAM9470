from pathlib import Path
import json
import numpy as np

root=Path(__file__).resolve().parents[1]
data=np.load(root/"data"/"processed"/"waste.npz")
correct=int(np.sum(data["true_labels"]==data["reported_predictions"]))
total=len(data["true_labels"])
print(json.dumps({"correct":correct,"total":total,"identification_rate_percent":100.0*correct/total},indent=2))
