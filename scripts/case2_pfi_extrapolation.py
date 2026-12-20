"""Case 2: PFI, "PFI_j != 0" does NOT mean x_j has prediction-relevant information.

Guarantee (Week 5, "Implications of PFI", point 2): PFI_j != 0 => x_j depends on y OR on the other
features x_-j (or both). So a large PFI can come purely from extrapolation: shuffling a feature that is
correlated with others creates data points that never occur, and the model's prediction there is
meaningless. The tempting conclusion "large PFI => x_j carries a lot of information about y" fails.

Construction on real data (the real-data version of the lecture's x1/x2 example):
- Diabetes: s1 (total cholesterol) and s2 (LDL cholesterol) have correlation 0.90.
- A linear model fits them with large coefficients of OPPOSITE sign that mostly cancel out
  (like f(x) ~ 0.3 x1 - 0.3 x2 in the lecture).
- Compare PFI with CFI (which does not extrapolate) for every feature.

Expected result: s1 has one of the largest PFI values, but a CFI close to 0. Shuffling s1 breaks the
s1/s2 link, so the two big coefficients no longer cancel out.
"""

import numpy as np
import pandas as pd

from iml_guarantees.data import load, split
from iml_guarantees.importance import cfi, conditional_sample, pfi
from iml_guarantees.models import loss_for, make_model, score
from iml_guarantees.plots import RESULTS, plot_importances, plot_permutation_scatter

X, y, task = load("diabetes")
data = split("diabetes", X, y, task)
model = make_model("linear", task).fit(data.X_train, data.y_train)
loss = loss_for(task)

print("Test R²:", score(model, data.X_test, data.y_test))
print("Coefficients:", dict(zip(X.columns, model.coef_.round(0))))
print("Correlation of s1 and s2:", X["s1"].corr(X["s2"]))

# Compare marginal and conditional perturbations of the same model.
pfi_values = pfi(model, data.X_test, data.y_test, loss)
cfi_values = cfi(model, data.X_test, data.y_test, loss)
table = pd.concat([pfi_values, cfi_values], ignore_index=True)
table["marginal_correlation_with_target"] = table["feature"].map(X.corrwith(y))
plot_importances(table, "Case 2: marginal vs. conditional importance",
                 "case2_pfi_vs_cfi.png", highlight=["s1", "s2"])

# Check what happens to the correlation after changing s1.
s1 = data.X_test["s1"]
s2 = data.X_test["s2"]
shuffled = np.random.default_rng(0).permutation(s1.to_numpy())
conditional = conditional_sample(data.X_test, "s1", np.random.default_rng(0))

plot_permutation_scatter(s1, s2, shuffled, "s1", "s2",
                         "Case 2: marginal permutation breaks dependence", "case2_scatter.png")
plot_permutation_scatter(s1, s2, conditional, "s1", "s2",
                         "Case 2: approximate conditional resampling", "case2_conditional_scatter.png")

print("Original correlation:", s1.corr(s2))
print("After permutation:", np.corrcoef(shuffled, s2)[0, 1])
print("After conditional sampling:", np.corrcoef(conditional, s2)[0, 1])
table.to_csv(RESULTS / "case2_pfi_vs_cfi.csv", index=False)
print(table.to_string(index=False))