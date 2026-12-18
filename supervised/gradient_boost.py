import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)
from sklearn.ensemble import GradientBoostingClassifier

import sys
from pathlib import Path

# setup.py lives in the project folder (one level up); make it importable
# also when this file is run directly, e.g. "python supervised/knn.py"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# all data preparation (cleaning, split, imputer, scaler) is done in setup.py
from setup import POSITION_NAMES, OUTPUT_DIR, X_train, X_test, y_train, y_test


# ==========================================
# 1. GRADIENT BOOSTING
# ==========================================

gradient_boosting = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
gradient_boosting.fit(X_train, y_train)


settings_text = "n_estimators = 100, learning_rate = 0.1, max_depth = 3"


# ==========================================
# 2. TEST-SET METRICS
# ==========================================

y_pred = gradient_boosting.predict(X_test)
y_proba = gradient_boosting.predict_proba(X_test)
classes = list(gradient_boosting.classes_)
class_names = [POSITION_NAMES[c] for c in classes]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
loss = log_loss(y_test, y_proba, labels=classes)


# ==========================================
# 3. EVALUATION
# ==========================================

def report():
    print("\n========== GRADIENT BOOSTING ==========")
    print("Settings:", settings_text)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision    : {precision * 100:.2f}%  (weighted)")
    print(f"Recall       : {recall * 100:.2f}%  (weighted)")
    print(f"F1-Score     : {f1 * 100:.2f}%  (weighted)")
    print(f"Log Loss     : {loss:.4f}  (lower is better)")

    print("\n========== CLASSIFICATION REPORT ==========")
    print(classification_report(y_test, y_pred, labels=classes,
                                target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=classes)

    print("\n========== CONFUSION MATRIX ==========")
    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title("Gradient Boosting Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_gradient_boosting.png", dpi=150)


def run_model():
    # used by positions.py and gui.py
    return y_test, y_pred, y_proba


if __name__ == "__main__":
    report()
    plt.show()
