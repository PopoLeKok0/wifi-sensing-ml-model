import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.rf_extended_results import save_confusion_matrix
from preprocessing.data_loader import CLASS_NAMES as UT_HAR_CLASSES, load_ut_har
from preprocessing.prepare_health import compact
from training.health import TEXT, train as train_health

DEFAULT_SETTINGS = {
    "task_name": "ut_har_closed",
    "arch": "temporal",
    "mode": "closed",
    "holdout": [],
    "epochs": 10,
    "seed": 17,
    "batch": 32,
    "lr": 0.001,
    "text_model": TEXT,
    "prompts": None,
    "prompt_style": "kinematic",
    "loss": "ce",
    "learn_temp": False,
    "metrics_dir": "results/metrics",
    "figures_dir": "results/figures",
}


def _materialize_ut_har_if_needed(data_file: Path, tmp_dir: Path) -> Path:
    data_file = Path(data_file)
    if data_file.name == "index.json" and data_file.is_file():
        return data_file.parent
    if data_file.is_dir() and (data_file / "index.json").is_file():
        return data_file

    # Convert raw UT-HAR split CSVs into temporary prepared [32, 128] clips
    ut_root = data_file.resolve().parent.parent
    splits = load_ut_har(ut_root)
    prepared_dir = tmp_dir / "ut_har_prepared"
    prepared_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    idx = 0
    for split_name, (X, y) in splits.items():
        for x_seq, label_id in zip(X, y):
            fname = f"{idx:07d}.npy"
            np.save(prepared_dir / fname, compact(x_seq))
            rows.append(
                {
                    "file": fname,
                    "id": f"{split_name}_{idx}",
                    "split": split_name,
                    "label": UT_HAR_CLASSES[int(label_id)],
                }
            )
            idx += 1
    (prepared_dir / "index.json").write_text(json.dumps(rows), encoding="utf-8")
    (prepared_dir / "protocol.json").write_text(
        json.dumps({"dataset": "ut-har", "root": str(ut_root)}, indent=2), encoding="utf-8"
    )
    return prepared_dir


def run(data_file, test_config=None):
    print("Running TemporalNet")
    settings = {**DEFAULT_SETTINGS, **((test_config or {}).get("temporal_net") or {})}
    prompts_path = None
    if settings["prompts"]:
        p = Path(settings["prompts"])
        prompts_path = p if p.is_absolute() else ROOT / p

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        prepared_dir = _materialize_ut_har_if_needed(Path(data_file), tmp_path)
        run_out = tmp_path / "run_out"

        args = SimpleNamespace(
            data=prepared_dir,
            out=run_out,
            arch=settings["arch"],
            mode=settings["mode"],
            holdout=list(settings["holdout"]),
            epochs=int(settings["epochs"]),
            seed=int(settings["seed"]),
            batch=int(settings["batch"]),
            lr=float(settings["lr"]),
            text_model=settings["text_model"],
            prompts=prompts_path,
            prompt_style=settings["prompt_style"],
            loss=settings["loss"],
            learn_temp=bool(settings["learn_temp"]),
            overwrite=True,
        )
        report = train_health(args)

        metrics_dir = ROOT / settings["metrics_dir"]
        metrics_dir.mkdir(parents=True, exist_ok=True)
        task_name = settings["task_name"]
        (metrics_dir / f"temporal_net_{task_name}.json").write_text(
            json.dumps(report, default=str, indent=2), encoding="utf-8"
        )

        # Save confusion matrix figure for closed-set or GZSL runs
        eval_block = report.get("gzsl") or report.get("closed")
        if eval_block and "confusion" in eval_block:
            cm = np.asarray(eval_block["confusion"], dtype=np.int64)
            class_names = eval_block.get("order") or report["seen"]
            y_true, y_pred = [], []
            for t_idx in range(cm.shape[0]):
                for p_idx in range(cm.shape[1]):
                    count = int(cm[t_idx, p_idx])
                    if count > 0:
                        y_true.extend([t_idx] * count)
                        y_pred.extend([p_idx] * count)
            if y_true:
                fig_settings = {
                    "metrics_dir": settings["metrics_dir"],
                    "figures_dir": settings["figures_dir"],
                }
                save_confusion_matrix(
                    np.asarray(y_true),
                    np.asarray(y_pred),
                    class_names,
                    f"TemporalNet - {task_name}",
                    fig_settings,
                    f"temporal_net_confusion_{task_name}",
                )

    return report


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/UT_HAR/data/X_test.csv"
    run(target)