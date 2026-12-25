import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import TensorDataset, DataLoader



# a shared function for one-hot encoding promoter sequences
def one_hot_encode(seq):
    mapping = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    matrix = np.zeros((len(seq), 4))

    # enumerate is needed to get the index from the string
    for index, base in enumerate(seq):
        # check regular base. If not, all zeros stay
        if base in mapping: 
            matrix[index, mapping.get(base)] = 1
    
    return matrix

# Do cross validation for linear regression. Averages AUC across 5 train/test splits. Needs a numpy promoter matrix and a df with a "label" column containing high vs low expression
def logistic_regression_cross_val(metadata, one_hot):
    y = metadata['high_expression'].values
    # use stratified k fold to average AUC across a couple of train splits
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_cv = cross_val_score(
        LogisticRegression(random_state=42),
        one_hot, y, cv=cv, scoring='roc_auc'
    )

    #print("Logistic Regression Cross-Val Results")
    #print(f"AUC scores per fold: {lr_cv.round(3)}")
    #print(f"Mean AUC: {lr_cv.mean():.3f}")
    #print(f"Std AUC:  {lr_cv.std():.3f}")

    return lr_cv

def random_forest_cross_val(metadata, one_hot):
    y = metadata['high_expression'].values
    # use stratified k fold to average AUC across a couple of train splits
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf_cv = cross_val_score(
        RandomForestClassifier(n_estimators=100, max_features='sqrt',
            random_state=42, n_jobs=-1),
        one_hot, y, cv=cv, scoring='roc_auc'
    )

    #print("Random Forest Cross-Val Results")
    #print(f"AUC scores per fold: {rf_cv.round(3)}")
    #print(f"Mean AUC: {rf_cv.mean():.3f}")
    #print(f"Std AUC:  {rf_cv.std():.3f}")

    return rf_cv

def tata_anywhere_cross_val(metadata):
    y = metadata['high_expression'].values
    tata_present = metadata[['tata_present']].values
    # use stratified k fold to average AUC across a couple of train splits
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ta_cv = cross_val_score(LogisticRegression(random_state=42), tata_present, y, cv=cv, scoring='roc_auc')

    #print("Random Foresr Cross-Val Results")
    #print(f"AUC scores per fold: {ta_cv.round(3)}")
    #print(f"Mean AUC: {ta_cv.mean():.3f}")
    #print(f"Std AUC:  {ta_cv.std():.3f}")

    return ta_cv

def MLP_train(metadata, one_hot):
    # X is your (2000, 800) one-hot matrix, y is (2000,) labels
    # 1. MPS needs float32, not NumPy's default float64
    X_t = torch.tensor(one_hot, dtype=torch.float32)
    y_t = torch.tensor(metadata['high_expression'].values, dtype=torch.float32)

    # same 80/20 test split, I'm confused about what stratify does. Make sure there are the same amount of high_expression in test and train?
    X_Train, X_test, y_train, y_test = train_test_split(
        X_t, y_t, test_size = 0.2, stratify = y_t, random_state=42
    )

    #Wrap in a DataLoader
    train_ds = TensorDataset(X_Train, y_train)
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

    print(train_ds)
    print(X_Train.shape, X_Train.dtype)


