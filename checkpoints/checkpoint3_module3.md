# Checkpoint 3: Genomics ML Tutorial
**Saved:** End of Module 3 (Random Forests), about to start Module 4 (Neural Networks)

---

## 1. Tutorial Name & Goal
**Tutorial:** Machine Learning for Genomics (custom, Claude-guided)
**Goal:** Predict whether a yeast (*S. cerevisiae*) gene is highly expressed based on its promoter sequence. Binary classification using one-hot encoded promoter sequences as input features.

---

## 2. Steps Completed Since Last Checkpoint
17. Learned how random forests work: decision trees, bootstrap sampling, random feature subsets per split, averaging votes
18. Corrected an earlier misconception: one-hot LR does *not* treat TATA at position 30 the same as at 150. It treats them as **completely unrelated features**, with no idea that neighbouring positions form a motif
19. Trained a random forest (100 trees, `max_features='sqrt'`) on the same 80/20 split as Module 2 → train acc 1.000, test acc 0.935, test AUC 0.982
20. Ran 5-fold CV for the forest → mean AUC 0.967 ± 0.012; paired fold-by-fold comparison showed RF beats LR on **all 5 folds** (~+0.015)
21. Overlaid LR and RF ROC curves → RF's gain is concentrated at **low false-positive rates** (better ranking of its most confident predictions)
22. Made an RF probability strip plot → 0 false negatives, ~13 false positives at threshold 0.5; probabilities never exceed ~0.93
23. Built a **v2 simulation** (2000 seqs) with a planted A + B motif interaction and a no-effect distractor
24. Found that **unshuffled CV folds** on ordered data gave misleading results; fixed with `StratifiedKFold(shuffle=True)` → LR 0.863 ± 0.014, RF 0.936 ± 0.008 (theoretical ceiling ≈ 0.95)
25. Computed impurity-based feature importances on v2 (positive control) → top 6 features spell **TATAAA** base by base
26. Tested direction of effect with real data: T at position 32 → 61.6% high expression vs 5.8% without
27. Tried permutation importance; learned that the scorer matters (accuracy vs AUC); fixed with `scoring='roc_auc'`
28. Hyperparameter tuning with `GridSearchCV` (4 × 3 grid) on the original data → all configurations tied (0.961–0.965); defaults were best; honest test AUC 0.980

---

## 3. Key Code & Config

**Variable naming:** `result` was renamed to **`promoter_1hot`** (the `(N, 800)` one-hot feature matrix).
**One-hot base order:** `{'A': 0, 'T': 1, 'G': 2, 'C': 3}`. Flattened index = `position * 4 + base_index`.

**Random forest:**
```python
rf = RandomForestClassifier(n_estimators=100, max_features='sqrt',
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred  = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]     # column order = rf.classes_ → [0, 1]
rf_train_acc = rf.score(X_train, y_train)     # train set, NOT test set
```

**Shuffled, stratified CV (use the same cv object for both models → paired comparison):**
```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_cv = cross_val_score(LogisticRegression(random_state=42), promoter_1hot, y,
                        cv=cv, scoring='roc_auc')
rf_cv = cross_val_score(RandomForestClassifier(n_estimators=100, max_features='sqrt',
                        random_state=42, n_jobs=-1), promoter_1hot, y,
                        cv=cv, scoring='roc_auc')
```

**Feature importances → positions and bases:**
```python
importances = rf.feature_importances_           # shape (800,), sums to 1
imp_matrix = importances.reshape(200, 4)        # one row per position, one column per base
position_imp = imp_matrix.sum(axis=1)           # total importance per position

bases = ['A', 'T', 'G', 'C']
top_idx = np.argsort(importances)[::-1][:10]
for idx in top_idx:
    pos, base_i = divmod(idx, 4)
```

**Direction of effect (compare rates, not counts):**
```python
has_T = df['sequence'].str[32] == "T"
print(df.groupby(has_T)['label'].agg(['mean', 'count']))
```

**Permutation importance (on the test set, scored by AUC):**
```python
result = permutation_importance(rf, X_test, y_test, n_repeats=10,
                                random_state=42, n_jobs=-1, scoring='roc_auc')
```

**Hyperparameter tuning:**
```python
param_grid = {'max_features': ['log2', 'sqrt', 0.1, 0.3],
              'min_samples_leaf': [1, 3, 10]}
search = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                      param_grid=param_grid, cv=cv, scoring='roc_auc')
search.fit(X_train, y_train)                    # training data only
best_rf = search.best_estimator_                # already refit on all of X_train
test_auc = roc_auc_score(y_test, best_rf.predict_proba(X_test)[:, 1])
```

---

## 4. Key Concepts Covered
- **Decision trees** — chains of yes/no splits; each split is conditional on those above it, so trees naturally model **AND / interaction** logic
- **Random forests** — bootstrap samples + random feature subsets → diverse trees whose averaged errors cancel; individual trees overfit, the forest generalizes
- **Why `random_state` matters for RF** — randomness in which sequences each tree sees and which features each split can use
- **Train accuracy 1.000 is expected for RF** — the test score is what matters
- **A motif is itself an interaction between positions** — LR gives partial credit for partial matches; trees can require every base (AND across positions). This is the most likely source of RF's advantage
- **AUC depends only on ranking** — an additive model can rank correctly even when effects are "synergistic" in probability terms, as long as each motif pushes in the same direction in every context
- **The representation matters** — LR's limitations depend on the features it's given; with motif-level features it could match a forest
- **Bayes ceiling** — when labels are partly random within groups, no model can reach AUC 1.0 (v2 ceiling ≈ 0.95)
- **Paired fold comparison** — same folds for both models removes shared fold difficulty
- **Unshuffled folds on ordered data** — leads to unrepresentative folds; a large CV std is the warning sign
- **Impurity importance (MDI)** — training-set based, no direction, biased toward many-valued features (not an issue for 0/1 one-hot), splits credit among correlated features
- **Permutation importance** — test-set based, metric-dependent; weak with redundant/correlated features (like one-hot motifs); shuffling a single one-hot column creates impossible sequences
- **Importance depends on the metric** — the B motif helps ranking (AUC) but not 0/1 decisions at threshold 0.5 (accuracy)
- **Parameters vs hyperparameters**; `n_estimators` can't cause overfitting; tuning on CV makes `best_score_` slightly optimistic, so the test set is used once at the end
- **When to prefer LR** — interpretability (signed coefficients, odds ratios, p-values), small data, good engineered features, generalizing to unseen combinations, calibrated probabilities; always use it as the baseline

---

## 5. Results So Far

**Original dataset (1000 seqs)**

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Test accuracy | 0.895 | 0.935 |
| Test AUC | 0.957 | 0.982 |
| CV mean AUC (5-fold, unshuffled) | 0.952 | 0.967 |
| CV std AUC | 0.011 | 0.012 |
| CV per fold | [0.968, 0.962, 0.939, 0.948, 0.942] | [0.989, 0.969, 0.964, 0.952, 0.959] |
| Optimal threshold | 0.35 | likely > 0.5 (not computed) |
| Tuned RF (best CV, shuffled, train set only) | — | 0.965 (`sqrt`, leaf 1) |
| Tuned RF honest test AUC | — | 0.980 |

**v2 simulation (2000 seqs, shuffled stratified 5-fold CV)**

| Model | CV mean AUC | CV std |
|---|---|---|
| Logistic Regression | 0.863 | 0.014 |
| Random Forest | 0.936 | 0.008 |
| Theoretical ceiling | ≈ 0.95 | — |

---

## 6. v2 Simulation Design (files: `data/promoters.v2.fa`, `data/expression.v2.tsv`, `data/promoters.1hot.v2.csv`, `data/promoter_by_expression.v2.csv`)

| Group (500 each) | Motifs | High-expression rate |
|---|---|---|
| genes 0–499 | TATAAA @30 + GGGCGCC @60 | 100% |
| genes 500–999 | TATAAA @30 only | 60% |
| genes 1000–1499 | GGGCGCC @60 only | 10% |
| genes 1500–1999 | none | 0% |

Plus a poly-A (AAAAAA @130) distractor in ~10% of sequences, with no effect on labels. GC content 0.38. File is **ordered by group**, so always shuffle folds.

---

## 7. Bugs Caught (worth remembering)
- `lr.fit = lr.fit(...)` overwrote the `fit` method — just call `lr.fit(...)`
- Training accuracy computed on `X_test` — always check that "train" and "test" numbers differ
- `prob_df['ans'] = y_test` — pandas aligns Series **by index label**, not position; use `np.asarray(y_test)`
- `search.fit(X_test, y_test)` — refit the whole search on the test set → fake AUC 1.000; use `search.best_estimator_`
- Variables silently held v2 data after the simulation — reload before switching datasets
- Sorting importances by `abs()` mixed useful and useless (negative) features

---

## 8. Open Optional Exercises
1. **Motif-level LR:** give LR just `tata_present` and `bred_present` on v2 data — predict where it lands relative to 0.863, 0.936, and ~0.95
2. **Sign-flip challenge:** design a v2 variant where LR *cannot* rank the groups correctly (e.g. B represses alone, activates with A)
3. **Paper question:** if both models give similar AUCs, which would you report for a "motif X drives expression" claim, and what evidence would you show?
4. **Importance plot on the original dataset**, now that the method passed the v2 positive control
5. Compute RF's optimal threshold (`roc_curve` + `argmax(tpr - fpr)`)
6. Grouped permutation importance (shuffle all 4 columns of a position together; or a whole motif block)

---

## 9. Next Step: Module 4 — Neural Networks (MLP + 1D CNN)
Motivation from Modules 2–3: both LR and RF see 800 independent columns. Neither knows that adjacent positions form a motif, and both must learn the same motif separately at every position. A 1D CNN uses filters (similar to position weight matrices) that slide along the sequence, so it can learn a motif once and recognize it anywhere.
Module 4 will need a deep learning library (e.g. PyTorch) installed in the virtual environment.

---

## 10. Resume Prompt (paste into a new chat)

I am resuming a custom ML genomics tutorial that was designed for me in a previous chat. Please continue it from where I left off.

**My background:**
- Python: beginner (comfortable with basics, new to ML)
- Genomics: familiar (I work with genomics data)
- Environment: Mac, VS Code, Python virtual environment, Jupyter notebooks

**Teaching style — please maintain this throughout:**
- Do not give me complete code — give me skeletons with guided gaps and interpretation questions
- Challenge me to understand what the code is doing, not just run it
- Ask me to interpret results biologically, not just computationally
- Give feedback on code I write before moving on
- After major sections, I will ask for a checkpoint markdown file to download

**The tutorial:**
- Topic: Predicting gene expression from promoter sequence in yeast (*S. cerevisiae*)
- ML framing: binary classification (high expression = 1, low expression = 0)
- Dataset: synthetic, 1000 promoter sequences, 200bp, seed=42
- Feature matrix variable is named `promoter_1hot` (shape `(1000, 800)`); one-hot order A, T, G, C
- Files on disk: `data/promoters.fa`, `data/expression.tsv`, `data/promoters.1hot.csv`, `data/promoter_by_expression.csv`, plus v2 simulation files (`*.v2.*`, 2000 seqs with planted TATAAA @30 and GGGCGCC @60)
- Notebooks: `verify_setup.ipynb`, `module1.ipynb`, `module2.ipynb`, `module3.ipynb`

**Modules complete:**
- Module 1: Data wrangling, EDA, one-hot encoding ✅
- Module 2: Logistic regression, train/test split, ROC/AUC, cross-validation ✅
- Module 3: Random forests, feature importances (MDI + permutation), StratifiedKFold, GridSearchCV ✅
- Module 4: Neural networks (MLP + 1D CNN) — NOT YET STARTED

**Results so far (original dataset):**
| Metric | LR | RF |
|---|---|---|
| Test AUC | 0.957 | 0.982 (tuned: 0.980) |
| CV mean AUC | 0.952 ± 0.011 | 0.967 ± 0.012 |

**Key takeaways from Module 3:**
- RF wins all 5 paired CV folds, most likely by recognizing complete motifs (AND across positions) instead of giving partial credit for partial matches
- Hyperparameter tuning made no difference; defaults were optimal
- Neither LR nor RF knows that adjacent positions form a motif, and both must relearn a motif at every position — this motivates the CNN

**Next step: Begin Module 4 — Neural Networks.** Start by checking/installing a deep learning library in my virtual environment, then explain conceptually how an MLP differs from LR and RF, before moving on to a 1D CNN. Compare results against the LR and RF baselines above.
