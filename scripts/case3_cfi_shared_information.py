"""Case 3: CFI, "CFI_j = 0" does NOT mean x_j is irrelevant for y.

Guarantee (Week 5, "Implications of CFI", point 2): if x_j is independent of y GIVEN x_-j, then CFI_j = 0.
Converse that FAILS: "CFI_j = 0 => x_j is useless for predicting y". A feature can be strongly
dependent on y and still get CFI = 0, when other features carry the same information
(x_j dependent on y, but independent of y given x_-j).

Construction on real data:
- Breast Cancer: mean radius, mean perimeter and mean area all measure tumour size (corr > 0.99).
- Logistic regression on all 30 features.
- For each size feature: CFI in the full model vs. the accuracy of a model that uses ONLY that feature.

Expected result: each size feature alone classifies ~87-88 % of tumours correctly (very relevant!),
but its CFI is ~0, because the other two size features already contain the same information.
"""

import pandas as pd

from iml_guarantees.data import load, split
from iml_guarantees.importance import cfi, pfi
from iml_guarantees.models import loss_for, make_model, score
from iml_guarantees.plots import RESULTS, plot_importances

size_features = ["mean radius", "mean perimeter", "mean area"]
features = size_features + ["worst concave points", "mean texture"]

X, y, task = load("breast_cancer")
data = split("breast_cancer", X, y, task)
model = make_model("linear", task).fit(data.X_train, data.y_train)
loss = loss_for(task)

print("Full model accuracy:", score(model, data.X_test, data.y_test))
print(X[size_features].corr().round(3))

pfi_values = pfi(model, data.X_test, data.y_test, loss, features=features)
cfi_values = cfi(model, data.X_test, data.y_test, loss, features=features)
table = pd.concat([pfi_values, cfi_values], ignore_index=True)

# Fit one logistic regression per feature to measure standalone accuracy.
standalone = {}
for feature in features:
    X_train = data.X_train[[feature]]
    X_test = data.X_test[[feature]]
    single_model = make_model("linear", task).fit(X_train, data.y_train)
    standalone[feature] = score(single_model, X_test, data.y_test)

table["standalone_test_accuracy"] = table["feature"].map(standalone)
majority = data.y_train.mode()[0]
print("Majority-class accuracy:", (data.y_test == majority).mean())

plot_importances(table, "Case 3: shared information", "case3_cfi.png",
                 highlight=size_features)
table.to_csv(RESULTS / "case3_cfi.csv", index=False)
print(table.to_string(index=False))
