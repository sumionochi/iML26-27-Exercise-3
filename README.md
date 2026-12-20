# iML 26/27 – Exercise 3: When Feature Importance Guarantees Break on Real Data

This submission goes for **Task 1 (1 point)**.

**Question:** the lecture (Week 5) gives guarantees such as "PFI_j ≠ 0 ⇒ the model relies on x_j" or
"x_j ⫫ y | x_-j ⇒ CFI_j = 0". What do these guarantees **not** say? We build four cases on **real data**
where the tempting reverse conclusion is wrong.

> **Result in one sentence:** 
Near-zero importance does not necessarily mean a feature is unused or useless. A large PFI need not indicate a large unique contribution and small individual LOCO values can hide an important group of features.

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

**Guarantee:** PFI_j ≠ 0 ⇒ the fitted model relies on x_j .

**Wrong reading:** If the fitted model relies on a feature, its population test PFI must be nonzero.

**Construction:** We add three independent noise features to Diabetes and train a random forest with 300 trees on only 100 observations. The same fitted model is evaluated on training and test data. Training R² is 0.922 and test R² is 0.444, indicating overfitting.

![PFI on training and test data](results/case1_pfi_train_vs_test.png)

| Noise feature | Train PFI (ΔMSE) | Test PFI (ΔMSE) | Mean absolute change in test predictions |
| ------------ | ---------------: | --------------: | ---------------------------------------: |
| noise0       | 149.55           | 10.00           | 2.43                                     |
| noise1       | 147.41           | 28.06           | 2.59                                     |
| noise2       | 145.16           | −13.22          | 2.61                                     |

**Explanation:** Shuffling noise features changes the fitted model's predictions, but the test PFI values are small compared with the original test MSE of 3200.36. The forest learned accidental patterns involving noise in the training data which do not help it generalize. In the population, independent noise can be replaced without changing the joint distribution so its test PFI is zero even when the fitted model uses it. The empirical estimates need not be exactly zero because we have finite test data and permutations.
### Case 2: PFI extrapolation. Large PFI, but no unique information about y

**Guarantee:** Nonzero population PFI implies that x_j depends on y, the other features, or both.

**Wrong reading:** A large PFI means the feature makes a large unique predictive contribution.

**Construction:** We fit linear regression on Diabetes using a 70/30 train/test split (seed 0). The test R² is 0.393. Total cholesterol (s1) and LDL cholesterol (s2) have correlation 0.897 and fitted coefficients of approximately −505 and +242.

![PFI vs. CFI](results/case2_pfi_vs_cfi.png)

| Feature | PFI (ΔMSE) | CFI (ΔMSE) |
| ------- | ---------: | ---------: |
| s1      | 1008.54    | 39.07      |
| s2      | 332.77     | 21.02      |

![Marginal permutation of s1](results/case2_scatter.png)

![Conditional resampling of s1](results/case2_conditional_scatter.png)

**Explanation:** The correlation between s1 and s2 in the test set changes from 0.912 to −0.097 after marginal permutation. Approximate conditional resampling retains a correlation of 0.908. Marginal shuffling creates unusual combinations of cholesterol measurements and disrupts the partial cancellation between the opposite-sign coefficients. This helps explain why PFI is much larger than CFI. The results indicate a much smaller unique contribution, not proof that the features have no unique information or are independent of y.

### Case 3: CFI = 0 for a feature that predicts y very well on its own

**Guarantee:** Conditional independence of x_j and y given x_-j implies zero population CFI with genuine conditional sampling.

**Wrong reading:** A feature with zero or near-zero CFI is useless for predicting y.

**Construction:** We fit logistic regression on Breast Cancer Wisconsin using all 30 features (70/30 stratified split, seed 0). Full-model test accuracy is 95.91%. We calculate CFI and PFI for three tumour size features and two comparison features, and fit a separate logistic regression using each feature alone.

![CFI and PFI of selected features](results/case3_cfi.png)

| Feature        | CFI (Δlog loss) | Accuracy using only this feature |
| -------------- | --------------: | -------------------------------: |
| mean radius    | −0.000104       | 87.13%                           |
| mean perimeter | 0.000170        | 88.30%                           |
| mean area      | −0.000051       | 87.72%                           |

**Explanation:** Each of these features achieves high standalone accuracy compared to the majority-class baseline of 62.57%. The three features are strongly correlated (0.987–0.998), so much of their information is already present in the other features. Conditional resampling therefore produces little change in loss. CFI estimates a feature's contribution given the other predictors, not its usefulness on its own. Near-zero estimated CFI does not prove exact conditional independence.

### Case 4: LOCO ≈ 0 for every size feature, but the size group matters

**Guarantee:** LOCO approximately measures whether the learner needs access to a feature by retraining without it.

**Wrong reading:** If removing individual features barely changes test loss, removing their entire group will also have little effect.

**Construction:** Using the same Breast Cancer Wisconsin split and logistic regression model as in Case 3, we remove each of the nine radius, perimeter and area features separately and then remove all nine at once. We refit the model each time. The full model's test accuracy is 95.91%.

![Individual and grouped LOCO](results/case4_loco.png)

| Removal                        | LOCO (Δlog loss) | Test accuracy |
| ------------------------------ | ---------------: | ------------: |
| mean radius                    | −0.00106         | 96.49%        |
| radius error (largest single)  | 0.00618          | 95.91%        |
| Sum of individual LOCO values   | 0.00783          | —             |
| All nine size features         | 0.05838          | 92.98%        |

**Explanation:** When one size feature is removed, the learner can compensate by using other correlated size features. Removing the whole group increases log loss from 0.08457 to 0.14294. Individual LOCO values cannot simply be added to obtain group LOCO. A negative value can occur when the refitted model happens to generalize better without the feature.

## 4. What does that mean in practice?

- PFI measures how much the fixed model's loss changes after shuffling a feature. Use test data for generalization and consider the effect of extrapolation.
- CFI estimates the feature's contribution given the other features. A small value can occur when useful information is shared with other predictors.
- LOCO measures the change in loss after refitting without a feature. Use grouped LOCO for correlated features to account for compensation.
- Near-zero estimated importance does not establish that a feature is unused or useless. These methods answer different questions.

## 5. Limitations

- We use two small, older benchmark datasets and one fixed train/test split. Our results illustrate limitations of the interpretations of theoretical guarantees, rather than formally proving general population-level statements.
- The three noise features in Case 1 are artificial controls added to real observations.
- The CFI sampler fits a linear regression on the evaluation covariates and shuffles residuals. It assumes approximately linear dependence and exchangeable residuals, and may still create unrealistic combinations. Exact population guarantees require genuine conditional sampling.
- PFI and CFI use only 10 repetitions. Error bars represent the standard deviation across repetitions, not confidence intervals. Results may depend on the split, model and software versions.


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

We used OpenAI Codex and ChatGPT (GPT-6.2) for this exercise. We first used AI to improve our understanding of the concepts of PFI, CFI and LOCO, their theoretical guarantees and limitations, overfitting, feature dependence and conditional sampling.

We then used AI assistance to develop and complete the code (datasets, models, importance methods, experiment scripts and tests), understand the implementation, interpret the experimental results and format this README.

We ran the experiments locally, reproduced the numerical results, generated the plots and verified that all five tests passed. We prepared the presentation ourselves without AI-generated slides. We take responsibility for the content of this repository.