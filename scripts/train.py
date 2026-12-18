from pathlib import Path
import json
import sys
import numpy as np

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from pcam.classifier import predict,train_linear_svc

synthetic=np.load(root/"data"/"augmented"/"pcam.npz")
mixtures=np.load(root/"data"/"processed"/"mix.npz")
reference_indices=np.where(mixtures["is_reference"])[0]
model=train_linear_svc(synthetic["spectra"],synthetic["labels"],mixtures["spectra"],mixtures["labels"],reference_indices)
test_mask=~mixtures["is_reference"]
predicted=predict(model,mixtures["spectra"][test_mask])
true_labels=mixtures["labels"][test_mask]
correct=int(np.sum(predicted==true_labels))
print(json.dumps({"correct":correct,"total":len(true_labels),"accuracy_percent":100.0*correct/len(true_labels)},indent=2))
