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

from iml_guarantees.data import load, split
from iml_guarantees.models import loss_for, make_model, score

X, y, task = load("breast_cancer")
SIZE_GROUP = [c for c in X.columns if any(k in c for k in ("radius", "perimeter", "area"))]
s = split("breast_cancer", X, y, task)
model = make_model("linear", task).fit(s.X_train, s.y_train)
print(f"test accuracy = {score(model, s.X_test, s.y_test):.3f}")
print("size group:", SIZE_GROUP)
loss = loss_for(task)

# TODO 1: groups = {c: [c] for c in SIZE_GROUP} plus {"ALL size features": SIZE_GROUP}
#         table = loco(model, s.X_train, s.y_train, s.X_test, s.y_test, loss, groups=groups)
# TODO 2: also report the test ACCURACY of the model without the whole group (refit it yourself).
# TODO 3: plot_importances(..., highlight=["ALL size features"]) -> results/case4_loco.png,
#         table -> results/case4_loco.csv
# TODO 4: README: sum of single LOCO values vs. group LOCO. Explain: the refit model compensates, so LOCO
#         measures what the LEARNER can do without x_j, not what the MODEL uses. Fix: drop groups.
# Optional: some single LOCO values may be slightly NEGATIVE. Why? (Week 5: LOCO can be < 0.)
