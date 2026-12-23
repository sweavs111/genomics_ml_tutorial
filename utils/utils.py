import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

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

def tata_anywhere_cross_val(metadata, one_hot):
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
    