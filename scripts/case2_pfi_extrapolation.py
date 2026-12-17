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

from iml_guarantees.data import load, split
from iml_guarantees.models import loss_for, make_model, score

X, y, task = load("diabetes")
s = split("diabetes", X, y, task)
model = make_model("linear", task).fit(s.X_train, s.y_train)
print(f"test R² = {score(model, s.X_test, s.y_test):.2f}")
print("coefficients:", dict(zip(X.columns, model.coef_.round(0))))
print(f"corr(s1, s2) = {X['s1'].corr(X['s2']):.2f}")
loss = loss_for(task)

# TODO 1: compute pfi(...) and cfi(...) on test data for all features, pd.concat them.
# TODO 2: plot_importances(..., highlight=["s1", "s2"]) -> results/case2_pfi_vs_cfi.png
# TODO 3: show the extrapolation: shuffle s1 once (np.random.default_rng(0).permutation) and call
#         plot_permutation_scatter(s1, s2, s1_shuffled, "s1", "s2", ...) -> results/case2_scatter.png
#         (CFI version for comparison: conditional_sample(s.X_test, "s1", rng) from importance.py)
# TODO 4: save the table to results/case2_pfi_vs_cfi.csv
# TODO 5: README: report PFI and CFI of s1, show the scatter, explain why the shuffled points are
#         "impossible patients" and why the opposite-sign coefficients blow up there.
