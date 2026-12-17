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

from iml_guarantees.data import load, split
from iml_guarantees.models import loss_for, make_model, score

SIZE = ["mean radius", "mean perimeter", "mean area"]

X, y, task = load("breast_cancer")
s = split("breast_cancer", X, y, task)
model = make_model("linear", task).fit(s.X_train, s.y_train)
print(f"test accuracy (all 30 features) = {score(model, s.X_test, s.y_test):.3f}")
print(X[SIZE].corr().round(3))
loss = loss_for(task)

# TODO 1: compute cfi(model, s.X_test, s.y_test, loss, features=SIZE + [two non-size features of your choice])
#         and pfi(...) for the same features.
# TODO 2: for each feature f: alone = make_model("linear", task).fit(s.X_train[[f]], s.y_train)
#         and its test accuracy score(alone, s.X_test[[f]], s.y_test). Put it in a table next to CFI.
# TODO 3: plot_importances(..., highlight=SIZE) -> results/case3_cfi.png; table -> results/case3_cfi.csv
# TODO 4: README: "high accuracy alone, CFI ~ 0" is the core finding. Explain with the definition:
#         resampling x_j GIVEN the others barely changes it, because the others determine it.
#         Mention what CFI really answers ("unique contribution"), so CFI = 0 is not "useless".
