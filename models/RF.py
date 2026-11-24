import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing.data_loader import CLASS_NAMES, load_from_test_file
from preprocessing.features import extract_features

RESULTS = ROOT / "results"

N_TREES = 300
SEED = 42


def train(X, y):
    model = RandomForestClassifier(
        n_estimators=N_TREES,
        class_weight="balanced",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(extract_features(X), y)
    return model


def predict(model, X):
    return model.predict(extract_features(X))


def predict_proba(model, X):
    return model.predict_proba(extract_features(X))


def get_scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "per_class": classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                           output_dict=True, zero_division=0),
    }


def plot_confusion(y_true, y_pred, path, title):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(data_file, test_config=None):
    print("Running Random Forest")

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_from_test_file(data_file)
    print("train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)

    start = time.time()
    model = train(X_train, y_train)
    print(f"Training took {time.time() - start:.1f}s")

    val_scores = get_scores(y_val, predict(model, X_val))
    y_pred = predict(model, X_test)
    test_scores = get_scores(y_test, y_pred)

    for name, s in [("val", val_scores), ("test", test_scores)]:
        print(f"{name}: accuracy={s['accuracy']:.4f} "
              f"balanced_accuracy={s['balanced_accuracy']:.4f} macro_f1={s['macro_f1']:.4f}")

    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0))

    name = Path(data_file).stem
    for folder in ["metrics", "figures", "models"]:
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)

    with open(RESULTS / "metrics" / f"rf_{name}.json", "w") as f:
        json.dump({"val": val_scores, "test": test_scores}, f, indent=2)
    plot_confusion(y_test, y_pred, RESULTS / "figures" / f"rf_confusion_{name}.png",
                   "Random Forest")
    joblib.dump(model, RESULTS / "models" / "rf.joblib")
    print("Results saved in results/")

    return test_scores


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/UT_HAR/data/X_test.csv"
    run(path)
