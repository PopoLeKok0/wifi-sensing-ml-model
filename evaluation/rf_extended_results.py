import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from preprocessing import csi_bench_loader as csi_bench
from preprocessing.rf_extended_features import BREATH_FEATURE_NAMES

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_NAME = "RF_extended"
PREFIX = "rf_extended"


def score(y, pred):
    return {
        "samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "predictions": pred,
    }


def without_predictions(result):
    return {k: v for k, v in result.items() if k != "predictions"}


def print_result(label, result):
    print(f"{label}: accuracy={result['accuracy']:.4f} "
          f"balanced_accuracy={result['balanced_accuracy']:.4f} macro_f1={result['macro_f1']:.4f}")


def repo_path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else BASE_DIR / path


def output_dirs(settings):
    dirs = repo_path(settings["metrics_dir"]), repo_path(settings["figures_dir"])
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def write_json(settings, name, content):
    metrics_dir, _ = output_dirs(settings)
    summary = {"model": MODEL_NAME, "run_time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "settings": settings, **content}
    (metrics_dir / f"{PREFIX}_{name}.json").write_text(json.dumps(summary, indent=2))
    return summary


def save_figure(fig, settings, name, **kwargs):
    _, figures_dir = output_dirs(settings)
    fig.savefig(figures_dir / f"{PREFIX}_{name}.png", dpi=150, **kwargs)
    plt.close(fig)


def save_confusion_matrix(y_true, y_pred, names, title, settings, name):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    size = max(4.5, 0.9 * len(names) + 1)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label="Fraction of true class")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=9)
    fig.tight_layout()
    save_figure(fig, settings, name)


def save_task_results(task, settings, results, extra, y_test, test_pred, names, title):
    metrics_dir, _ = output_dirs(settings)
    report = classification_report(y_test, test_pred, labels=range(len(names)), target_names=names,
                                   digits=4, zero_division=0)
    print(report)
    save_confusion_matrix(y_test, test_pred, names, title, settings, f"confusion_{task}")
    (metrics_dir / f"{PREFIX}_report_{task}.txt").write_text(report)
    summary = write_json(settings, task, {
        "task": task, **extra,
        "results": {model: {split: without_predictions(r) for split, r in splits.items()}
                    for model, splits in results.items()},
    })
    print("Results saved in results/")
    return summary


def save_breathing_heatmap(d, y_test, test_pred, names, settings, cutoff_hz=1.0):
    cv = d["test"][0][:, BREATH_FEATURE_NAMES.index("cv_p50")]
    meta = d["meta"].loc[d["test_ids"]].assign(y=y_test, cv=cv, correct=y_test == test_pred)
    meta = meta[meta["difficulty"] == "easy"]
    ok = meta[meta["correct"]]
    both = ok.groupby(["environment", "device"])["y"].nunique()
    both = both[both == len(names)]
    if both.empty:
        print("No room/device with every class classified correctly; heatmap skipped")
        return
    env, device = both.index[0]
    same = meta[(meta["environment"] == env) & (meta["device"] == device)]
    picked = []
    for label in range(len(names)):
        median = same.loc[same["y"] == label, "cv"].median()
        candidates = ok[(ok["environment"] == env) & (ok["device"] == device) & (ok["y"] == label)]
        picked.append(candidates.iloc[(candidates["cv"] - median).abs().argmin()])

    fig, axes = plt.subplots(1, len(picked), figsize=(5.5 * len(picked), 4.5), sharey=True)
    for col, row in enumerate(picked):
        x = csi_bench.read_sample(d["root"] / row["file_path"]).astype(np.float64)
        x = x[x.std(axis=1) > 1e-6]
        change = 100 * (x / x.mean(axis=1, keepdims=True) - 1)
        spectrum = np.fft.rfft(change, axis=1)
        spectrum[:, np.fft.rfftfreq(x.shape[1], 1 / csi_bench.SAMPLE_RATE) > cutoff_hz] = 0
        slow = np.fft.irfft(spectrum, n=x.shape[1], axis=1)
        seconds = x.shape[1] / csi_bench.SAMPLE_RATE
        im = axes[col].imshow(slow, aspect="auto", cmap="RdBu_r", vmin=-10, vmax=10,
                              extent=[0, seconds, len(slow), 0])
        axes[col].set(title=names[int(row["y"])], xlabel="Time (s)",
                      ylabel="Subcarrier" if col == 0 else None)
    fig.colorbar(im, ax=axes.tolist(), label=f"Amplitude change (%), below {cutoff_hz:g} Hz")
    fig.suptitle(f"CSI-Bench breathing: empty room vs. sleeping person (room {env}, same device)")
    save_figure(fig, settings, "breathing_csi_heatmap", bbox_inches="tight")


def save_ablation_plot(rows, settings):
    labels = list(rows)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(labels, [rows[l]["test"]["macro_f1"] for l in labels], color="#4C78A8")
    ax.axvline(rows["all features"]["test"]["macro_f1"], color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Test macro-F1", xlim=(0.4, 1.0), title="Breathing detection - feature group ablation")
    fig.tight_layout()
    save_figure(fig, settings, "breathing_ablation")


def save_open_set_plot(rows, settings):
    names = {"extended": "Extended RF", "base_rf": "Base RF"}
    hidden = list(next(iter(rows.values())))
    x = np.arange(len(hidden))
    width = 0.8 / len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, metric, title in [(axes[0], "auroc", "AUROC (known vs unknown)"),
                              (axes[1], "unknown_detected", "Unknown samples rejected")]:
        for i, (feature_set, r) in enumerate(rows.items()):
            ax.bar(x + (i - (len(rows) - 1) / 2) * width, [r[h][metric] for h in hidden], width,
                   label=names.get(feature_set, feature_set))
        ax.set_xticks(x, hidden, rotation=45, ha="right")
        ax.set(title=title, ylim=(0, 1.2), xlabel="Hidden activity")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper left", ncol=2)
    axes[0].set_ylabel("Score")
    fig.suptitle("UT-HAR open-set recognition: one activity hidden from training")
    fig.tight_layout()
    save_figure(fig, settings, "open_set")


def save_learning_curve_plot(rows, settings):
    sizes = [r["train_samples"] for r in rows.values()]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for split in ("val", "test"):
        ax.plot(sizes, [r[split]["macro_f1"] for r in rows.values()], marker="o", label=split)
    ax.set(xlabel="Training samples", ylabel="Macro-F1", title="Breathing detection - learning curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, settings, "breathing_learning_curve")
