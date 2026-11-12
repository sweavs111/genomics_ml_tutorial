# Checkpoint 2: Genomics ML Tutorial
**Saved:** End of Module 2, about to start Module 3

---

## 1. Tutorial Name & Goal
**Tutorial:** Machine Learning for Genomics (custom, Claude-guided)  
**Goal:** Predict whether a yeast (*S. cerevisiae*) gene is highly expressed based on its promoter sequence. Binary classification using one-hot encoded promoter sequences as input features.

---

## 2. Steps Completed Since Last Checkpoint
7. Answered EDA interpretation questions (GC content, TATA fractions, histogram)
8. Implemented one-hot encoder from scratch with ambiguous base (N) handling
9. Applied encoder to all 1000 sequences → 3D array `(1000, 200, 4)`, flattened to `(1000, 800)`
10. Saved processed feature matrix and dataframe to disk
11. Implemented train/test split (80/20, random_state=42)
12. Trained logistic regression classifier, achieved accuracy 0.895, AUC 0.957
13. Explored predicted probabilities with custom scatter plot (pred vs P_high, colored by ground truth)
14. Generated classification report (precision, recall, F1 by class)
15. Plotted ROC curve, found optimal threshold of 0.35
16. Ran 5-fold cross-validation → mean AUC 0.952, std 0.011

---

## 3. Key Code & Config

**One-hot encoder (final version with N handling):**
```python
def one_hot_encode(seq):
    mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    matrix = np.zeros((len(seq), 4))
    for index, base in enumerate(seq):
        if base in mapping:
            matrix[index, mapping[base]] = 1
    return matrix
```

**Encoding all sequences:**
```python
result = np.stack(df['sequence'].apply(one_hot_encode))  # (1000, 200, 4)
result = result.reshape(1000, -1)                         # (1000, 800)
```

**Train/test split:**
```python
X_train, X_test, y_train, y_test = train_test_split(
    result, y, test_size=0.2, random_state=42
)
```

**Logistic regression:**
```python
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)
```

**Optimal threshold:**
```python
fpr, tpr, thresholds = roc_curve(y_test, y_proba[:, 1])
optimal_idx = (tpr - fpr).argmax()
optimal_threshold = thresholds[optimal_idx]  # → 0.35
```

**Cross-validation:**
```python
cv_scores = cross_val_score(
    LogisticRegression(random_state=42),
    result, y, cv=5, scoring='roc_auc'
)
# AUC per fold: [0.968, 0.962, 0.939, 0.948, 0.942]
# Mean: 0.952, Std: 0.011
```

---

## 4. Key Concepts Covered
- **Data leakage** — why you can't evaluate on training data
- **Train/test split** — 80/20, random_state for reproducibility
- **Accuracy vs AUC** — accuracy is % correct; AUC measures ranking quality across all thresholds
- **Precision vs recall** — precision = quality of positive calls; recall = completeness of positive calls
- **ROC curve** — visualizes TPR vs FPR tradeoff; optimal threshold via `argmax(tpr - fpr)`
- **Cross-validation** — K-fold gives stable estimate; low std (0.011) = model is consistent
- **Logistic regression limitations** — linear model, no positional awareness, no interaction effects between motifs

---

## 5. Results So Far
| Metric | Value |
|---|---|
| Test accuracy | 0.895 |
| Test AUC | 0.957 |
| CV mean AUC (5-fold) | 0.952 |
| CV std AUC | 0.011 |
| Optimal threshold | 0.35 |

---

## 6. Logistic Regression Limitations Identified
- Linear model — cannot learn synergistic motif interactions
- No positional awareness — TATA at position 30 treated same as position 150
- Binary only — cannot predict quantitative expression levels
- Feature-blind — cannot incorporate chromatin state, cell cycle, etc. without manual addition

---

## 7. Next Step
**Module 3: Random Forests** — a non-linear ensemble method that can capture motif interactions and provide feature importance scores to understand what the model is learning.
