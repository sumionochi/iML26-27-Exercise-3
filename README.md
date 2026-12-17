# iML 26/27 – Exercise 3: When Feature Importance Guarantees Break on Real Data

This submission goes for **Task 1 (1 point)**.

**Question:** the lecture (Week 5) gives guarantees such as "PFI_j ≠ 0 ⇒ the model relies on x_j" or
"x_j ⫫ y | x_-j ⇒ CFI_j = 0". What do these guarantees **not** say? We build four cases on **real data**
where the tempting reverse conclusion is wrong.

> **Result in one sentence:** _TODO, write this last._

---

## 1. Methods in one table

| Method | How feature j is "removed"                       | Refit? | Guarantee from the lecture                     |
| ------ | ------------------------------------------------ | ------ | ---------------------------------------------- |
| PFI    | shuffle column j                                 | no     | PFI_j ≠ 0 ⇒ model relies on x_j                |
| CFI    | resample x_j **given** the other features        | no     | x_j ⫫ y given x_-j ⇒ CFI_j = 0                 |
| LOCO   | drop column j, train a new model                 | yes    | ≈ does the **learner** need x_j?               |

Importance = test loss after removing − test loss before (MSE for regression, log loss for
classification). PFI and CFI are averaged over 10 repetitions. CFI uses a simple conditional sampler:
x̃_j = (linear prediction of x_j from x_-j) + shuffled residuals ([`importance.py`](iml_guarantees/importance.py)).

## 2. Datasets

| Dataset                                          | Rows | Features | Task                          | Why it is useful here                                   |
| ------------------------------------------------ | ---: | -------: | ----------------------------- | ------------------------------------------------------- |
| **Diabetes** (Efron et al., 2004)                |  442 |       10 | regression: disease progress. | s1 / s2 (cholesterol) correlated 0.90; small → overfits |
| **Breast Cancer Wisconsin** (Street et al., 1993) |  569 |       30 | benign vs. malignant tumour   | radius / perimeter / area: same information, r > 0.99   |

Both ship with scikit-learn (offline). In Case 1 we add 3 pure-noise columns whose true importance is 0.

## 3. Cases

### Case 1: PFI on train vs. test data. The model relies on a feature, test PFI says 0

_TODO: guarantee, construction, plot `results/case1_*.png`, numbers, explanation._

### Case 2: PFI extrapolation. Large PFI, but no unique information about y

_TODO_

### Case 3: CFI = 0 for a feature that predicts y very well on its own

_TODO_

### Case 4: LOCO ≈ 0 for every size feature, but the size group matters

_TODO_

## 4. What does that mean in practice?

_TODO: 3–4 bullets. Which question does each method really answer? What should a user do?_

## 5. Limitations

_TODO: e.g. linear conditional sampler, one split, two datasets, noise columns are artificial._

## 6. Reproduce

```bash
uv sync --extra dev
uv run pytest                                   # tests on the lecture's synthetic examples
uv run python scripts/case1_pfi_train_vs_test.py
uv run python scripts/case2_pfi_extrapolation.py
uv run python scripts/case3_cfi_shared_information.py
uv run python scripts/case4_loco_refit.py
```

```
iml_guarantees/
├── data.py        # Diabetes, Breast Cancer, noise columns, train/test split
├── models.py      # linear / forest models, losses
├── importance.py  # PFI, CFI (with conditional sampler), LOCO (single features or groups)
└── plots.py       # bar chart of importances, scatter before/after permutation
scripts/           # one script per case, each writes its plot and table to results/
tests/             # the methods reproduce the lecture's synthetic examples
presentation/      # presentation.pdf
```

## References

- Breiman, L. (2001). Random forests. _Machine Learning_, 45(1), 5–32.
- Efron, B., Hastie, T., Johnstone, I., & Tibshirani, R. (2004). Least angle regression. _The Annals of
  Statistics_, 32(2), 407–499.
- Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a
  variable's importance by studying an entire class of prediction models simultaneously. _Journal of
  Machine Learning Research_, 20(177), 1–81.
- König, G., Molnar, C., Bischl, B., & Grosse-Wentrup, M. (2021). Relative feature importance. In
  _25th International Conference on Pattern Recognition (ICPR)_, 9318–9325.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free
  predictive inference for regression. _Journal of the American Statistical Association_, 113(523),
  1094–1111.
- Molnar, C., König, G., Herbinger, J., Freiesleben, T., Dandl, S., Scholbeck, C. A., Casalicchio, G.,
  Grosse-Wentrup, M., & Bischl, B. (2022). General pitfalls of model-agnostic interpretation methods for
  machine learning models. In _xxAI – Beyond Explainable AI_ (LNCS 13200, pp. 39–68). Springer.
- Strobl, C., Boulesteix, A.-L., Kneib, T., Augustin, T., & Zeileis, A. (2008). Conditional variable
  importance for random forests. _BMC Bioinformatics_, 9, 307.
- Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor
  diagnosis. In _Biomedical Image Processing and Biomedical Visualization_ (SPIE 1905, pp. 861–870).

## AI statement

_TODO (mandatory, write it yourselves): what AI was used for, what you did yourselves._
