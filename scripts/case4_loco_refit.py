"""Case 4: LOCO, refitting hides how much a group of features matters.

Guarantee (Week 5, "Interpretation of LOCO", point 3): LOCO only APPROXIMATELY tells whether the learner
needs x_j, and it says nothing about whether the fitted model relies on x_j or whether x_j is
informative (points 1 and 2: "in general, no"), because LOCO trains a new model.
Statement that FAILS: "LOCO_j ~ 0 for every feature in a group => the group is unimportant".

Construction on real data:
- Breast Cancer: 9 size features (radius, perimeter, area, each as mean, error and worst value).
- Logistic regression on all 30 features.
- LOCO for each size feature on its own vs. LOCO for the whole group dropped at once (groups=...).

Expected result: every single size feature has LOCO ~ 0 (the refit model just uses another size
feature instead), but dropping the whole group clearly increases the test loss.
"""

from sklearn.base import clone

from iml_guarantees.data import load, split
from iml_guarantees.importance import loco
from iml_guarantees.models import loss_for, make_model, predict, score
from iml_guarantees.plots import RESULTS, plot_importances

X, y, task = load("breast_cancer")
data = split("breast_cancer", X, y, task)
model = make_model("linear", task).fit(data.X_train, data.y_train)
loss = loss_for(task)

size_features = [
    feature for feature in X.columns
    if any(name in feature for name in ("radius", "perimeter", "area"))
]

# Define one removal per feature and one removal of the entire group.
groups = {feature: [feature] for feature in size_features}
groups["ALL size features"] = size_features

table = loco(model, data.X_train, data.y_train, data.X_test, data.y_test,
             loss, groups=groups)

# Report accuracy in addition to the loss difference returned by LOCO.
accuracies = {}
for name, removed in groups.items():
    kept = [feature for feature in X.columns if feature not in removed]
    reduced = clone(model).fit(data.X_train[kept], data.y_train)
    accuracies[name] = score(reduced, data.X_test[kept], data.y_test)

table["refit_test_accuracy"] = table["feature"].map(accuracies)
table["baseline_test_log_loss"] = loss(data.y_test, predict(model, data.X_test))
print("Full model accuracy:", score(model, data.X_test, data.y_test))
print("Size features:", size_features)

plot_importances(table, "Case 4: individual vs. group LOCO", "case4_loco.png",
                 highlight=["ALL size features"])
table.to_csv(RESULTS / "case4_loco.csv", index=False)
print(table.to_string(index=False))
print("Sum of individual LOCO:", table.loc[table.feature != "ALL size features", "importance"].sum())
print("Group LOCO:", table.loc[table.feature == "ALL size features", "importance"].iloc[0])
