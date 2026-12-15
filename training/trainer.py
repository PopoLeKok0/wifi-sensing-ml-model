from pathlib import Path
from types import SimpleNamespace

from training.health import TEXT, predict, train


def train_health_experiment(
    data_dir,
    out_dir,
    arch="temporal",
    mode="closed",
    holdout=None,
    epochs=25,
    seed=17,
    batch=16,
    lr=0.001,
    text_model=TEXT,
    prompts=None,
    prompt_style="kinematic",
    loss="ce",
    learn_temp=False,
    overwrite=False,
):
    args = SimpleNamespace(
        data=Path(data_dir),
        out=Path(out_dir),
        arch=arch,
        mode=mode,
        holdout=list(holdout or []),
        epochs=epochs,
        seed=seed,
        batch=batch,
        lr=lr,
        text_model=text_model,
        prompts=Path(prompts) if prompts else None,
        prompt_style=prompt_style,
        loss=loss,
        learn_temp=learn_temp,
        overwrite=overwrite,
    )
    return train(args)


def predict_clip(checkpoint_path, clip_path, labels=None, text_model=None):
    args = SimpleNamespace(
        checkpoint=Path(checkpoint_path),
        clip=Path(clip_path),
        labels=list(labels) if labels else None,
        text_model=text_model,
    )
    return predict(args)