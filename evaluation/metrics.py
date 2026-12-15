import numpy as np


def classification_metrics(y, p, k):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.int64)
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = cm.diagonal()
    support = cm.sum(1)
    recall = tp / np.maximum(1, support)
    precision = tp / np.maximum(1, cm.sum(0))
    return dict(
        accuracy=float(tp.sum() / np.maximum(1, cm.sum())),
        balanced_accuracy=float(recall[support > 0].mean()) if (support > 0).any() else 0.0,
        macro_f1=float((2 * tp / np.maximum(1, support + cm.sum(0)))[support > 0].mean())
        if (support > 0).any()
        else 0.0,
        recall=recall.tolist(),
        precision=precision.tolist(),
        support=support.tolist(),
        confusion=cm.tolist(),
    )


def calibrated_gzsl_metrics(logits, targets, n_seen):
    """Sweep calibration bias gamma on seen classes to compute peak H* and AUSUC."""
    seen_mask = np.arange(logits.shape[1]) < n_seen
    gammas = np.linspace(-1.0, 1.0, 201)
    curve = []
    best_h, best_g, best_s, best_u = -1.0, 0.0, 0.0, 0.0

    for g in gammas:
        adj = logits.copy()
        adj[:, seen_mask] -= g
        preds = adj.argmax(axis=1)
        cm = np.bincount(
            targets * logits.shape[1] + preds, minlength=logits.shape[1] ** 2
        ).reshape(logits.shape[1], -1)
        support = cm.sum(1)
        recall = cm.diagonal() / np.maximum(1, support)
        s = float(recall[:n_seen][support[:n_seen] > 0].mean())
        u = float(recall[n_seen:][support[n_seen:] > 0].mean())
        h = 2 * s * u / (s + u) if (s + u) > 0 else 0.0
        curve.append((s, u, h, float(g)))
        if h > best_h:
            best_h, best_g, best_s, best_u = h, float(g), s, u

    pts = sorted(set((round(s, 6), round(u, 6)) for s, u, _, _ in curve))
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ausuc = float(trapz([p[1] for p in pts], [p[0] for p in pts])) if len(pts) > 1 else 0.0
    return dict(
        H_calibrated=best_h,
        S_at_best_H=best_s,
        U_at_best_H=best_u,
        best_gamma=best_g,
        AUSUC=ausuc,
    )