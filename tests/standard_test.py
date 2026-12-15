import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.health_model import Encoder
from preprocessing.build_union import build_union
from preprocessing.prepare_health import compact
from training.trainer import predict_clip, train_health_experiment


def test_checkpoints_load_and_infer():
    ckpt_dir = ROOT / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*.pt"))
    assert len(ckpts) >= 5, f"Expected 5 pretrained checkpoints in {ckpt_dir}, found {len(ckpts)}"
    dummy = torch.randn(2, 32, 128)
    for ck_path in ckpts:
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        net = Encoder(ck["arch"], ck["outputs"]).eval()
        net.load_state_dict(ck["weights"])
        with torch.no_grad():
            out = net(dummy)
        assert out.shape == (2, ck["outputs"]), f"Unexpected shape from {ck_path.name}: {out.shape}"
    print(f"[PASS] Loaded & verified {len(ckpts)} checkpoints.")


def test_prepare_union_train_predict():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        rng = np.random.default_rng(42)

        # Build two synthetic prepared datasets and merge them with build_union
        for ds_name, classes in [("ds_a", ["walk", "fall", "sit down"]), ("ds_b", ["walk", "box", "pick up"])]:
            ds_dir = tmp_path / ds_name
            ds_dir.mkdir(parents=True, exist_ok=True)
            rows = []
            idx = 0
            for split in ("train", "val", "test"):
                for label in classes:
                    for _ in range(3):
                        raw = rng.standard_normal((200, 52), dtype=np.float32)
                        clip = compact(raw)
                        assert clip.shape == (32, 128)
                        fname = f"{idx:07d}.npy"
                        np.save(ds_dir / fname, clip)
                        rows.append({"file": fname, "id": f"{ds_name}_{idx}", "split": split, "label": label})
                        idx += 1
            (ds_dir / "index.json").write_text(json.dumps(rows), encoding="utf-8")
            (ds_dir / "protocol.json").write_text(json.dumps({"dataset": ds_name}), encoding="utf-8")

        union_dir = tmp_path / "union_test"
        counts, labels = build_union([tmp_path / "ds_a", tmp_path / "ds_b"], union_dir)
        assert counts == {"train": 18, "val": 18, "test": 18}
        assert labels == ["box", "fall", "pick up", "sit down", "walk"]

        # Closed-set TemporalNet smoke test
        closed_out = tmp_path / "run_closed"
        rep_closed = train_health_experiment(
            union_dir, closed_out, arch="temporal", mode="closed", epochs=2, batch=4, seed=17
        )
        assert rep_closed["parameters"] == 12725
        assert "closed" in rep_closed

        # Single-clip prediction
        sample_clip = union_dir / "0000000.npy"
        preds = predict_clip(closed_out / "best.pt", sample_clip)
        assert len(preds) == 5

        # Open-vocabulary ZSL + calibrated GZSL smoke test (using deterministic random:64 text bank)
        zsl_out = tmp_path / "run_zsl"
        rep_zsl = train_health_experiment(
            union_dir,
            zsl_out,
            arch="temporal",
            mode="text",
            holdout=["fall", "box"],
            text_model="random:64",
            prompt_style="bare",
            loss="siglip",
            learn_temp=True,
            epochs=2,
            batch=4,
            seed=17,
        )
        assert "zsl" in rep_zsl and "gzsl" in rep_zsl
        assert "H_calibrated" in rep_zsl["gzsl"] and "AUSUC" in rep_zsl["gzsl"]

    print("[PASS] End-to-end prepare -> build_union -> TemporalNet closed & ZSL/GZSL -> predict.")


if __name__ == "__main__":
    test_checkpoints_load_and_infer()
    test_prepare_union_train_predict()
    print("All integration tests passed!")