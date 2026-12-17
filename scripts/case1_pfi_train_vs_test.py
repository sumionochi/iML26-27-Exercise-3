"""Case 1: PFI, "PFI_j != 0 => the model relies on x_j", but the converse does not hold.

Guarantee (Week 5, "Implications of PFI", point 1): if PFI_j != 0, the model relies on x_j.
Converse that FAILS: "the model relies on x_j => PFI_j != 0". On test data PFI can be ~0 for a feature
the model clearly uses, because PFI can only be non-zero if shuffling breaks a dependence that exists in
the data. Noise the model memorised from the training rows is not in the test rows.

Construction on real data:
- Diabetes + 3 pure-noise columns (add_noise_features). Their true importance is known: 0.
- A random forest trained on only 100 rows, so it overfits (train R² >> test R²).
- PFI on TRAIN data vs. PFI on TEST data.

Expected result: the noise columns get a clearly positive PFI on train data (the forest uses them)
and about 0 on test data. Real features drop too, but stay clearly above 0 (bmi, s5).
"""

from iml_guarantees.data import add_noise_features, load, split
from iml_guarantees.models import loss_for, make_model, score

X, y, task = load("diabetes")
X = add_noise_features(X, n=3)
s = split("diabetes", X, y, task, train_size=100)
model = make_model("forest", task).fit(s.X_train, s.y_train)
print(f"R² train = {score(model, s.X_train, s.y_train):.2f}, test = {score(model, s.X_test, s.y_test):.2f}")
loss = loss_for(task)

# TODO 1: compute PFI on train data:  pfi(model, s.X_train, s.y_train, loss)
#         and on test data:           pfi(model, s.X_test, s.y_test, loss)
#         Rename the "method" column to "PFI train" / "PFI test" so the plot shows both, then pd.concat.
# TODO 2: plot with plot_importances(..., highlight=["noise0", "noise1", "noise2"]) -> results/case1_*.png
# TODO 3: save the table to results/case1_pfi_train_vs_test.csv
# TODO 4: write in the README: the numbers for the noise columns, and WHY train and test differ
#         (spurious patterns exist only in the train rows; see Week 5 slide "PFI - test vs. training data").
# Optional: repeat with train_size=300 or a linear model: does the gap shrink? Why?
