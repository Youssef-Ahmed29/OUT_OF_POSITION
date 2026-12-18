"""Shared data preparation for every model script.

Loads the dataset, cleans it, makes the stratified 80/20 split and fits the
median imputer and the StandardScaler ONCE on the training data. All 11
features are kept. The model scripts in supervised/ (knn.py, Logistic.py, tree.py,
random_forest.py, gradient_boost.py, naive_bayes.py) do no preprocessing at
all: they import the ready X_train / X_test from here, so every model is
trained and tested on exactly the same data.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

POSITION_NAMES = {0: "Defender", 1: "Attacker", 2: "Goalkeeper", 3: "Midfielder"}

COLUMNS = [
    "Age", "Height", "Matches", "Minutes/Match", "Goals/Match",
    "Assists/Match", "Yellow Cards/Match", "Red Cards/Match",
    "Shots/Match", "Pass Success Rate", "Aerials Won", "class"
]
# every column except the label is used as a feature (none are dropped)
FEATURES = COLUMNS[:-1]

# physically plausible ranges - anything outside would be invalid
VALID_RANGES = {
    "Age": (14, 50), "Height": (140, 220), "Matches": (0, 1000),
    "Minutes/Match": (0, 120), "Goals/Match": (0, 5), "Assists/Match": (0, 5),
    "Yellow Cards/Match": (0, 2), "Red Cards/Match": (0, 1),
    "Shots/Match": (0, 15), "Pass Success Rate": (0, 100), "Aerials Won": (0, 20)
}

RANDOM_STATE = 42
TEST_SIZE = 0.2


# ==========================================
# 1. LOAD DATASET
# ==========================================

def load_raw():
    """Read the dataset exactly as stored (no cleaning at all)."""
    with open(DATASET_PATH, "r") as file:
        lines = file.readlines()

    data_start = next(
        i for i, line in enumerate(lines)
        if line.strip().upper() == "@DATA"
    )

    return pd.read_csv(
        StringIO("".join(lines[data_start + 1:])),
        header=None,
        names=COLUMNS,
        comment="%",
        na_values=["?", "", " "]
    )


# ==========================================
# 2. CLEAN DATASET
# ==========================================
# (the dataset has no missing values and no duplicates, but the checks are
#  kept so the script stays safe if the file changes)

def clean_dataset(raw):
    df = raw.apply(pd.to_numeric, errors="coerce")      # everything must be numeric
    df = df.dropna(subset=["class"])                    # a row without a label is useless
    df = df.drop_duplicates()                           # duplicates could leak into the test set
    df["class"] = df["class"].astype(int)               # class was stored as float (0.0 ... 3.0)
    df = df.reset_index(drop=True)

    # Pass Success Rate = 0 only happens for players with 1-2 matches and a few
    # minutes: it means "no data", not "every pass failed" -> treat as missing.
    # It is filled by the imputer below, which learns the median from the
    # training data only.
    df.loc[df["Pass Success Rate"] == 0, "Pass Success Rate"] = np.nan
    return df


df = clean_dataset(load_raw())


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

X = df[FEATURES]
y = df["class"]


# ==========================================
# 4. SPLIT DATASET
# ==========================================

# raw (not yet imputed / scaled) split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# same 5 stratified folds for every hyperparameter search (training data only)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ==========================================
# 5. IMPUTER AND SCALER (fitted on the training data only)
# ==========================================

# median: the features are skewed
imputer = SimpleImputer(strategy="median").set_output(transform="pandas")
imputer.fit(X_train_raw)

# StandardScaler: needed by KNN (distances), Logistic Regression and Naive
# Bayes; the tree models are scale-invariant, so it does not change them
scaler = StandardScaler().set_output(transform="pandas")
scaler.fit(imputer.transform(X_train_raw))


def prepare(raw_features):
    """Impute and scale raw feature values with the imputer and scaler fitted
    above (used for the test set and for new players typed into the GUI)."""
    return scaler.transform(imputer.transform(raw_features[FEATURES]))


# ready-to-use data for every model
X_train = prepare(X_train_raw)
X_test = prepare(X_test_raw)
