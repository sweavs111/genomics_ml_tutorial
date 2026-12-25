# Checkpoint 4: Genomics ML Tutorial
**Saved:** Module 4 (Neural Networks), mid-module — after v3 dataset build and LR/RF baselines, before the MLP

---

## 1. Tutorial Name & Goal
**Tutorial:** Machine Learning for Genomics (custom, Claude-guided)
**Goal:** Predict whether a yeast (*S. cerevisiae*) gene is highly expressed from its promoter sequence. Binary classification.

**Module 4 goal:** Build an MLP and a 1D CNN, and show that a CNN's built-in assumptions (adjacency + weight sharing) matter when motifs are not at a fixed position.

---

## 2. Steps Completed in Module 4

1. Installed PyTorch 2.15.0 in the venv; verified MPS (Apple GPU) is available
2. Covered conceptually how an MLP differs from LR (hidden layer + ReLU = learned features) and from RF (all columns at once vs. one column per split)
3. Worked through the column-shuffle thought experiment: LR, RF, and MLP are all invariant to column order; a CNN is not
4. Covered how a 1D CNN works: filters as learned PWMs, sliding windows, feature maps, max-pooling
5. Designed and built the **v3 dataset** — TATA at random positions, both strands, poly-A distractor
6. Debugged the generator across several rounds (see section 4)
7. Produced **clean** and **noisy** variants of v3 from the same high-expression sequences
8. Ran LR and RF baselines on both v3 variants with `StratifiedKFold(shuffle=True)`
9. Ran a "TATA anywhere" positive control to establish the ceiling on each variant

**Not yet started:** the MLP itself, and the CNN.

---

## 3. Key Code & Config

**PyTorch setup:**
```python
import torch
print(torch.__version__)                      # 2.15.0
print(torch.backends.mps.is_available())      # True
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
```
Note: **MPS does not support float64.** NumPy defaults to float64, so tensors must be cast to `float32`.

**v3 generator — final design:**
```python
N_GENES = 2000               # 1000 high, 1000 low
PROMOTER_LENGTH = 200
TATA_BOX = "TATAAA"          # reverse complement TTTATA used ~33% of the time
POLYA    = "AAAAAA"          # distractor, ~20% of ALL sequences, both strands
rng = np.random.default_rng(seed=42)

def random_sequence(length, rng, gc_content=0.38):
    """Background + optional poly-A distractor. Full recipe lives here so the
    clean-set rejection loop regenerates through the same process."""
    at = (1 - gc_content) / 2
    gc = gc_content / 2
    probs = [at, at, gc, gc]                 # A, T, G, C
    seq = ''.join(rng.choice(BASES, size=length, p=probs))
    if rng.random() < 0.2:
        seq = insert_motif(seq, rng, POLYA, position=pick_location(POLYA, rng))
    return seq

def insert_motif(seq, rng, motif, position):
    seq = list(seq)
    if rng.random() < 0.33:                  # ~1/3 of motifs on the minus strand
        motif = reverse_complement(motif)
    for i, base in enumerate(motif):
        seq[position + i] = base
    return ''.join(seq)

def pick_location(motif, rng):
    to_add = rng.integers(0, 160)            # 0-based; yields 20-179
    if (20 + to_add + len(motif)) > PROMOTER_LENGTH:
        raise ValueError("Inserted motif will extend out of the promoter")
    return 20 + to_add

def check_tata(seq):
    return 1 if TATA_BOX in seq or reverse_complement(TATA_BOX) in seq else 0
```

High-expression genes get exactly one planted TATA. Low-expression genes get background only; for the **clean** set, any low sequence containing a TATA (planted poly-A can create one, or it arises by chance) is regenerated until TATA-free.

**Files produced:**
- `../data/promoters_clean.v3.fa`
- `../data/promoters_noisy.v3.fa`
- `../data/expression.v3.tsv` (shared labels; high = rows 0–999)
- `../data/promoters.1hot.{CLEAN,NOISY}.v3.csv`
- `../data/promoter_by_expression.{CLEAN,NOISY}.v3.csv`

**Reusable CV helpers** (in `utils/utils.py`): `one_hot_encode`, `logistic_regression_cross_val`, `random_forest_cross_val`, both using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `scoring='roc_auc'`.

**PyTorch data setup (gaps not yet filled):**
```python
X_t = torch.tensor(X, dtype=______)          # float32 — MPS cannot use float64
y_t = torch.tensor(y, dtype=torch.float32)
X_train, X_test, y_train, y_test = train_test_split(
    X_t, y_t, test_size=____, stratify=____, random_state=42
)
train_dl = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=______)
```

---

## 4. Decisions, Deviations & Bugs Caught

**Design decisions for v3:**
- TATA position uniform over 20–179 (vs. fixed ~30 in v1/v2)
- ~33% of motifs planted as reverse complement
- Poly-A as a deliberate distractor with no association to the label
- Two variants from identical high-expression sequences, so clean-vs-noisy differences come only from the low class
- Rows still ordered by class — **always use `shuffle=True` in StratifiedKFold**

**Bugs found and fixed:**
1. `round(rng.random() * 160)` made the two endpoint positions half as likely as the rest → replaced with `rng.integers`
2. Off-by-one in the overflow guard (`+ 1` would wrongly reject a valid start at 194)
3. `ValueError(...)` written without `raise` — a guard that could never fire
4. `random_sequence` inserted `TATA_BOX` where `POLYA` was intended, **and** returned a freshly generated sequence, discarding everything planted. The second bug masked the first; observed poly-A rates (~21%) looked plausible because they matched the *chance* rate, so the validation appeared to pass
5. Earlier version regenerated rejected clean sequences as bare backgrounds, stripping their poly-A distractors and creating a leak (poly-A weakly associated with high expression). Fixed by moving the poly-A step inside `random_sequence`

**Lesson recorded:** a validation that matches expectation can still be hiding a bug. Where possible, check against what the numbers would look like if the code did *nothing*.

**Noise decision:** keep both variants. ~30% of low-expression sequences contain a chance TATA (predicted ~29% from 0.31⁶ × ~195 positions × 2 strands), which caps the noisy set's AUC at ~0.85.

---

## 5. Current State / Results

**Module 4 results on v3 (5-fold CV AUC):**

| Model | v3 CLEAN | v3 NOISY |
|---|---|---|
| Logistic regression | 0.549 ± 0.027 | 0.538 ± 0.016 |
| Random forest | 0.501 ± 0.027 | 0.524 ± 0.021 |
| "TATA anywhere" single feature (ceiling) | **1.000 ± 0.000** | **0.855 ± 0.015** |
| MLP | not yet run | not yet run |
| 1D CNN | not yet run | not yet run |

**Baselines from earlier modules (original fixed-position dataset):**

| Metric | LR | RF |
|---|---|---|
| Test AUC | 0.957 | 0.982 (tuned: 0.980) |
| CV mean AUC | 0.952 ± 0.011 | 0.967 ± 0.012 |

**Interpretation:**
- LR and RF collapse to near chance when the motif moves. With TATA uniform over 160 positions, each position carries only ~6 positive examples, and neither model can pool evidence across positions. Confirmed by independent re-simulation (LR 0.533, RF 0.533).
- What little signal LR retains is global AT content, not the motif: AT content alone scores ~0.63, i.e. *better* than the full 800-column one-hot matrix, which buries that weak signal in noise.
- One hand-engineered feature reaches 1.000 on the clean set. It encodes exactly the two things LR/RF lack: adjacent bases form a unit, and the same motif counts anywhere.
- The noisy ceiling of 0.855 matches the tie-rule prediction (0.70 + 0.30 × 0.5 = 0.85) almost exactly.
- Chance TATAs cost nothing in v1 because the models looked at one fixed column; they cost nothing here either, but only because the models never found the motif at all.

---

## 6. Next Step

Build the **MLP** in PyTorch, as both a first training loop and an informative control (fully connected = no adjacency, no weight sharing), then the **1D CNN**.

**Open questions to answer first:**
1. Prediction: on v3 clean, will the MLP beat LR's 0.549, land about the same, or approach 1.0? Justify from what a fully connected layer can represent.
2. Fill the four gaps in the PyTorch data-setup code above.
3. Why `shuffle=True` on the training DataLoader? (Rows are ordered by class.)
4. What should `shuffle` be for a test loader, and why does it not matter there?
5. Side question: why is the chance poly-A rate (~22%) lower than the chance TATA rate (~28%) when both are 6-mers with the same base composition? (Think about runs like `AAAAAAAA`.)

**Expected caveat for the CNN:** it is not guaranteed to reach 1.000. It must discover the TATA filter by gradient descent from random initialization and can get stuck. High 0.90s would be the result we're looking for.

---

## 7. Resume Prompt for a New Chat

> We're resuming the genomics ML tutorial from this checkpoint — Module 4, Neural Networks.
>
> Completed: Modules 1–3 (data wrangling/one-hot, logistic regression, random forests) plus Module 4 setup — PyTorch 2.15.0 installed with MPS available, MLP and CNN concepts covered, and a new **v3 dataset** built with TATA boxes at random positions 20–179 on both strands, in clean (no TATA in low-expression promoters) and noisy (~30% chance TATAs) variants.
>
> Key result so far: LR and RF collapse to near chance on v3 (0.549 and 0.501 clean) while a single "TATA anywhere" feature scores 1.000, because neither model knows that adjacent bases form a motif or that the same motif can appear anywhere.
>
> Next: build the MLP in PyTorch as a first training loop and a control, then the 1D CNN, comparing against the table in section 5. Please pick up from the open questions in section 6.