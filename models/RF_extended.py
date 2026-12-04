import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from evaluation.rf_extended_results import (print_result, repo_path, save_ablation_plot,
                                            save_breathing_heatmap, save_learning_curve_plot,
                                            save_open_set_plot, save_task_results, score,
                                            without_predictions, write_json)
from models import RF as base_rf
from preprocessing import csi_bench_loader as csi_bench
from preprocessing.features import extract_features as base_features
from preprocessing.rf_extended_features import (BREATH_FEATURE_GROUPS, BREATH_FEATURE_NAMES,
                                             breath_columns_without, breath_group_columns,
                                             extract_features, load_breathing_split)
from preprocessing.data_loader import CLASS_NAMES as ACTIVITY_CLASSES, load_ut_har

DEFAULT_SETTINGS = {
    "tasks": ["activity", "breathing"],

    "n_estimators": 300,
    "max_depth": None,
    "min_samples_leaf": 1,
    "class_weight": "balanced",
    "random_state": 42,

    "fft_bands": 4,
    "time_segments": 5,
    "compare_baseline": True,

    "breathing_root": "data/CSI_Bench",
    "breathing_train_samples": None,
    "breathing_val_samples": 5000,
    "breathing_test_samples": None,
    "breathing_seed": 42,
    "breathing_tune_threshold": True,
    "breathing_drop_groups": ["breathing_rhythm"],
    "breathing_curve_sizes": [5000, 15000, 30000, None],

    "open_set": True,
    "open_set_accept_rate": 0.95,

    "metrics_dir": "results/metrics",
    "figures_dir": "results/figures",
}


def train_rf(X, y, settings):
    model = RandomForestClassifier(
        n_estimators=settings["n_estimators"],
        max_depth=settings["max_depth"],
        min_samples_leaf=settings["min_samples_leaf"],
        class_weight=settings["class_weight"],
        random_state=settings["random_state"],
        n_jobs=-1,
    )
    return model.fit(X, y)


def predict_with_threshold(model, X, positive, threshold):
    other = next(c for c in model.classes_ if c != positive)
    p = model.predict_proba(X)[:, list(model.classes_).index(positive)]
    return np.where(p >= threshold, positive, other).astype(np.int64)


def fit_breathing(X_train, y_train, X_val, y_val, settings):
    model = train_rf(X_train, y_train, settings)
    positive = int(np.bincount(y_train).argmin())
    if not settings["breathing_tune_threshold"]:
        return model, positive, 0.5
    candidates = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f1s = [f1_score(y_val, predict_with_threshold(model, X_val, positive, t), average="macro")
           for t in candidates]
    return model, positive, float(candidates[int(np.argmax(f1s))])


def fit_and_score(X_train, y_train, d, cols, settings):
    (X_val, y_val), (X_test, y_test) = d["val"], d["test"]
    model, positive, threshold = fit_breathing(X_train[:, cols], y_train, X_val[:, cols], y_val, settings)
    val = score(y_val, predict_with_threshold(model, X_val[:, cols], positive, threshold))
    test = score(y_test, predict_with_threshold(model, X_test[:, cols], positive, threshold))
    return threshold, val, test


def load_activity(data_file, settings):
    root = (repo_path(settings["data_root"]) if settings.get("data_root")
            else Path(data_file).resolve().parent.parent)
    return load_ut_har(root)


def run_activity(data_file, settings):
    print("\nActivity recognition (UT-HAR)")
    splits = load_activity(data_file, settings)
    X_train, y_train = splits.pop("train")
    print("train:", X_train.shape, "val:", splits["val"][0].shape, "test:", splits["test"][0].shape)

    start = time.time()
    feats = {name: extract_features(X, settings["fft_bands"], settings["time_segments"])
             for name, (X, _) in {"train": (X_train, y_train), **splits}.items()}
    n_features = feats["train"].shape[1]
    model = train_rf(feats["train"], y_train, settings)
    print(f"Training took {time.time() - start:.1f}s")
    results = {"extended": {name: score(y, model.predict(feats[name])) for name, (_, y) in splits.items()}}
    for name, r in results["extended"].items():
        print_result(name, r)

    if settings["compare_baseline"]:
        start = time.time()
        base = base_rf.train(X_train, y_train)
        print(f"Base RF training took {time.time() - start:.1f}s")
        results["base_rf"] = {name: score(y, base_rf.predict(base, X)) for name, (X, y) in splits.items()}
        for name, r in results["base_rf"].items():
            print_result(f"base RF {name}", r)

    extra = {"dataset": "UT-HAR", "n_features": n_features}
    if settings["open_set"]:
        Xs = {"train": X_train, **{name: X for name, (X, _) in splits.items()}}
        ys = {"train": y_train, **{name: y for name, (_, y) in splits.items()}}
        extra["open_set"] = open_set_results(Xs, ys, feats, settings)

    y_test = splits["test"][1]
    return save_task_results(
        "activity", settings, results, extra,
        y_test, results["extended"]["test"]["predictions"], ACTIVITY_CLASSES,
        "Extended RF - UT-HAR activity (test)")


def load_breathing(settings, train=True):
    root = repo_path(settings["breathing_root"])
    meta = csi_bench.load_metadata(root)
    _, names = csi_bench.load_label_mapping(root)
    data = {"root": root, "meta": meta, "names": names}
    for split in (["train"] if train else []) + ["val", "test"]:
        X, y, ids = load_breathing_split(root, split, settings[f"breathing_{split}_samples"],
                                         settings["breathing_seed"], meta)
        data[split] = (X, y)
        data[f"{split}_ids"] = ids
    return data


def run_breathing(settings):
    print("\nBreathing detection (CSI-Bench)")
    d = load_breathing(settings)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = d["train"], d["val"], d["test"]
    names = d["names"]

    row_of = {sample_id: i for i, sample_id in enumerate(d["test_ids"])}
    tiers = {tier: [row_of[i] for i in csi_bench.load_split_ids(d["root"], f"test_{tier}") if i in row_of]
             for tier in ("easy", "medium", "hard")}

    majority = int(np.bincount(y_train).argmax())
    majority_result = {"test": score(y_test, np.full_like(y_test, majority))}

    left_out = settings["breathing_drop_groups"]
    cols = breath_columns_without(left_out)
    print("train:", X_train[:, cols].shape, "val:", X_val[:, cols].shape, "test:", X_test[:, cols].shape)

    start = time.time()
    model, positive, threshold = fit_breathing(X_train[:, cols], y_train, X_val[:, cols], y_val, settings)
    print(f"Training took {time.time() - start:.1f}s")
    print(f"{names[positive]} threshold: {threshold:.2f}")

    test_pred = predict_with_threshold(model, X_test[:, cols], positive, threshold)
    result = {"val": score(y_val, predict_with_threshold(model, X_val[:, cols], positive, threshold)),
              "test": score(y_test, test_pred)}
    result.update({f"test_{t}": score(y_test[rows], test_pred[rows]) for t, rows in tiers.items() if rows})
    for split, r in result.items():
        print_result(split, r)
    print_result(f"always {names[majority]} test", majority_result["test"])

    order = np.argsort(model.feature_importances_)[::-1][:10]
    importances = {BREATH_FEATURE_NAMES[cols[i]]: float(model.feature_importances_[i]) for i in order}

    save_breathing_heatmap(d, y_test, test_pred, names, settings)
    return save_task_results(
        "breathing", settings, {"extended": result, "majority_class": majority_result},
        {"dataset": "CSI-Bench BreathingDetection", "left_out_feature_groups": left_out,
         "n_features": len(cols), "decision_threshold": {"class": names[positive], "threshold": threshold},
         "top_feature_importances": importances},
        y_test, test_pred, names, "Extended RF - CSI-Bench breathing (test)")


def run_breathing_ablation(settings):
    print("\nBreathing feature ablation (CSI-Bench)")
    d = load_breathing(settings)
    X_train, y_train = d["train"]

    all_cols = list(range(len(BREATH_FEATURE_NAMES)))
    group_cols = {g: breath_group_columns(g) for g in BREATH_FEATURE_GROUPS}
    configs = {"all features": all_cols}
    configs.update({f"only {g}": cols for g, cols in group_cols.items()})
    configs.update({f"without {g}": [c for c in all_cols if c not in cols] for g, cols in group_cols.items()})

    rows = {}
    for label, cols in configs.items():
        threshold, val, test = fit_and_score(X_train, y_train, d, cols, settings)
        rows[label] = {"n_features": len(cols), "threshold": threshold,
                       "val": without_predictions(val), "test": without_predictions(test)}
        print(f"{label} ({len(cols)} features): val macro_f1={val['macro_f1']:.4f} "
              f"test macro_f1={test['macro_f1']:.4f}")

    save_ablation_plot(rows, settings)
    print("Results saved in results/")
    return write_json(settings, "breathing_ablation",
                      {"experiment": "breathing_ablation", "feature_groups": BREATH_FEATURE_GROUPS,
                       "results": rows})


def run_breathing_learning_curve(settings):
    print("\nBreathing learning curve (CSI-Bench)")
    d = load_breathing(settings, train=False)
    cols = breath_columns_without(settings["breathing_drop_groups"])

    rows = {}
    for size in settings["breathing_curve_sizes"]:
        X_train, y_train, ids = load_breathing_split(d["root"], "train", size,
                                                     settings["breathing_seed"], d["meta"])
        start = time.time()
        threshold, val, test = fit_and_score(X_train, y_train, d, cols, settings)
        seconds = time.time() - start
        rows[str(len(ids))] = {"train_samples": len(ids), "threshold": threshold,
                               "train_seconds": round(seconds, 1),
                               "val": without_predictions(val), "test": without_predictions(test)}
        print(f"train {len(ids)}: val macro_f1={val['macro_f1']:.4f} "
              f"test macro_f1={test['macro_f1']:.4f} ({seconds:.1f}s)")

    save_learning_curve_plot(rows, settings)
    print("Results saved in results/")
    return write_json(settings, "breathing_learning_curve",
                      {"experiment": "breathing_learning_curve", "results": rows})


UNKNOWN = -1


def open_set_fold(feats, ys, hidden, settings):
    known_train = ys["train"] != hidden
    model = train_rf(feats["train"][known_train], ys["train"][known_train], settings)

    known_val = ys["val"] != hidden
    val_conf = model.predict_proba(feats["val"][known_val]).max(axis=1)
    threshold = float(np.quantile(val_conf, 1 - settings["open_set_accept_rate"]))

    proba = model.predict_proba(feats["test"])
    conf = proba.max(axis=1)
    closed_pred = model.classes_[proba.argmax(axis=1)]
    pred = np.where(conf >= threshold, closed_pred, UNKNOWN)

    y_test = ys["test"]
    is_unknown = y_test == hidden
    truth = np.where(is_unknown, UNKNOWN, y_test)
    labels = [c for c in model.classes_] + [UNKNOWN]
    return {
        "threshold": threshold,
        "auroc": float(roc_auc_score(is_unknown, -conf)),
        "unknown_detected": float((pred[is_unknown] == UNKNOWN).mean()),
        "known_rejected": float((pred[~is_unknown] == UNKNOWN).mean()),
        "known_accuracy_closed": float(accuracy_score(y_test[~is_unknown], closed_pred[~is_unknown])),
        "known_accuracy_open": float(accuracy_score(truth[~is_unknown], pred[~is_unknown])),
        "open_macro_f1": float(f1_score(truth, pred, labels=labels, average="macro", zero_division=0)),
    }


def open_set_results(Xs, ys, extended_feats, settings):
    print("\nOpen-set recognition (one activity hidden from training)")
    feature_sets = {
        "extended": extended_feats,
        "base_rf": {name: base_features(X) for name, X in Xs.items()},
    }

    metrics = ["auroc", "unknown_detected", "known_rejected", "known_accuracy_closed",
               "known_accuracy_open", "open_macro_f1"]
    rows = {}
    for feature_set, feats in feature_sets.items():
        start = time.time()
        rows[feature_set] = {ACTIVITY_CLASSES[h]: open_set_fold(feats, ys, h, settings)
                             for h in range(len(ACTIVITY_CLASSES))}
        rows[feature_set]["mean"] = {m: float(np.mean([r[m] for r in rows[feature_set].values()]))
                                     for m in metrics}
        print(f"{feature_set} training took {time.time() - start:.1f}s")
        for hidden, r in rows[feature_set].items():
            print(f"{feature_set} hidden {hidden}: auroc={r['auroc']:.4f} "
                  f"unknown_detected={r['unknown_detected']:.4f} "
                  f"known_accuracy={r['known_accuracy_open']:.4f} open_macro_f1={r['open_macro_f1']:.4f}")

    save_open_set_plot(rows, settings)
    return {
        "setup": "one activity hidden from training at a time; threshold on the highest class "
                 "probability set so that open_set_accept_rate of known val samples are accepted",
        "accept_rate": settings["open_set_accept_rate"],
        "results": rows,
    }


TASKS = {
    "activity": run_activity,
    "breathing": lambda data_file, settings: run_breathing(settings),
    "breathing_ablation": lambda data_file, settings: run_breathing_ablation(settings),
    "breathing_learning_curve": lambda data_file, settings: run_breathing_learning_curve(settings),
}


def run(data_file, test_config):
    print("Running Random Forest Extended")
    settings = {**DEFAULT_SETTINGS, **((test_config or {}).get("rf_extended") or {})}

    unknown = [t for t in settings["tasks"] if t not in TASKS]
    if unknown:
        raise ValueError(f"Unknown task(s) {unknown}; choose from {list(TASKS)}")
    return {task: TASKS[task](data_file, settings) for task in settings["tasks"]}


if __name__ == "__main__":
    tasks = sys.argv[1:] or DEFAULT_SETTINGS["tasks"]
    run(BASE_DIR / "data/UT_HAR/data/X_test.csv", {"rf_extended": {"tasks": tasks}})
