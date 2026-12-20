"""Case 1: PFI, "PFI_j != 0 => the model relies on x_j", but the converse does not hold.

Guarantee (Week 5, "Implications of PFI", point 1): if PFI_j != 0, the model relies on x_j.
Converse that FAILS: "the model relies on x_j => PFI_j != 0". On test data PFI can be ~0 for a feature
the model clearly uses, because PFI can only be non-zero if shuffling breaks a dependence that exists in
the data. Noise the model memorised from the training rows is not in the test rows.

Construction on real data:
- Diabetes + 3 pure-noise columns (add_noise_features). They are independent noise by construction, so their population test PFI is zero.
- A random forest trained on only 100 rows, so it overfits (train R² >> test R²).
- PFI on TRAIN data vs. PFI on TEST data.

Expected result: the noise columns get a clearly positive PFI on train data (the forest uses them)
and much smaller PFI relative to baseline loss on test data. Some real features
(e.g. bmi, s5) remain clearly important.
"""

import numpy as np
import pandas as pd

from iml_guarantees.data import add_noise_features, load, split
from iml_guarantees.importance import pfi
from iml_guarantees.models import loss_for, make_model, predict, score
from iml_guarantees.plots import RESULTS, plot_importances

X, y, task = load("diabetes")
X = add_noise_features(X, n=3)
data = split("diabetes", X, y, task, train_size=100)
model = make_model("forest", task).fit(data.X_train, data.y_train)
loss = loss_for(task)

print("Train R²:", score(model, data.X_train, data.y_train))
print("Test R²:", score(model, data.X_test, data.y_test))

# Compute importance for the same fitted model on both datasets.
train_pfi = pfi(model, data.X_train, data.y_train, loss)
test_pfi = pfi(model, data.X_test, data.y_test, loss)
train_pfi["method"] = "PFI train"
test_pfi["method"] = "PFI test"
table = pd.concat([train_pfi, test_pfi], ignore_index=True)

# Check whether shuffling a feature changes predictions, even if loss barely changes.
rng = np.random.default_rng(0)
original_predictions = predict(model, data.X_test)
changes = {}
for feature in X.columns:
    distances = []
    for _ in range(10):
        shuffled = data.X_test.copy()
        shuffled[feature] = rng.permutation(shuffled[feature].to_numpy())
        difference = predict(model, shuffled) - original_predictions
        distances.append(np.abs(difference).mean())
    changes[feature] = float(np.mean(distances))

table["mean_abs_test_prediction_change"] = table["feature"].map(changes)
table["baseline_mse"] = table["method"].map({
    "PFI train": loss(data.y_train, predict(model, data.X_train)),
    "PFI test": loss(data.y_test, original_predictions),
})

plot_importances(table, "Case 1: train vs. test PFI", "case1_pfi_train_vs_test.png",
                 highlight=["noise0", "noise1", "noise2"])
table.to_csv(RESULTS / "case1_pfi_train_vs_test.csv", index=False)
print(table.to_string(index=False))
