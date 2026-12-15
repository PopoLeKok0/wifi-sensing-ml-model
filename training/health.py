import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import classification_metrics, calibrated_gzsl_metrics
from models.health_model import Encoder, prototypes

TEXT = 'sentence-transformers/all-MiniLM-L6-v2'
ARCH = [
    'rf', 'mlp', 'gru', 'cnn',
    'temporal', 'temporal-no-delta', 'temporal-no-dilation', 'temporal-avg-only',
    'sensefi-lenet', 'sensefi-resnet18'
]


class Clips(Dataset):
    def __init__(self, root, rows, labels):
        self.root, self.rows = Path(root), rows
        self.ids = {c: i for i, c in enumerate(labels)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return torch.from_numpy(np.load(self.root / r['file'])), self.ids[r['label']]


def metrics(y, p, k):
    return classification_metrics(y, p, k)


def scores(net, x, bank, scale=15.0):
    z = net(x)
    return z if bank is None else scale * F.normalize(z, dim=1) @ bank.T


@torch.inference_mode()
def evaluate(net, loader, bank, k, device, scale=15.0, return_raw=False):
    net.eval()
    targets, predictions, all_logits = [], [], []
    for x, y in loader:
        logit = scores(net, x.to(device), bank, scale=scale)
        all_logits.append(logit.cpu().numpy())
        predictions.extend(logit.argmax(1).cpu().tolist())
        targets.extend(y.tolist())
    y_np, p_np = np.asarray(targets), np.asarray(predictions)
    res = metrics(y_np, p_np, k)
    if return_raw:
        return res, np.concatenate(all_logits, axis=0), y_np
    return res


def extract_rf_features(root, rows, classes):
    """Extract per-band statistical, temporal-difference, and 4-segment features [N, 416]."""
    root = Path(root)
    ids = {c: i for i, c in enumerate(classes)}
    feats, targets = [], []
    for r in rows:
        x = np.load(root / r['file'])  # [32, 128]
        dx = np.diff(x, axis=-1, prepend=x[:, :1])
        q25, q75 = np.percentile(x, [25, 75], axis=-1)
        seg_means = x.reshape(32, 4, 32).mean(axis=-1)  # [32, 4]
        f = np.concatenate([
            x.mean(axis=-1),
            x.std(axis=-1),
            x.max(axis=-1),
            x.min(axis=-1),
            q75 - q25,
            np.sqrt((x ** 2).mean(axis=-1)),
            np.abs(dx).mean(axis=-1),
            dx.std(axis=-1),
            np.abs(dx).max(axis=-1),
            seg_means.reshape(-1),
        ])
        feats.append(f)
        targets.append(ids[r['label']])
    return np.asarray(feats, dtype=np.float32), np.asarray(targets, dtype=np.int64)


def train_rf(a, rows, labels, seen, unseen):
    if a.mode != 'closed' or unseen:
        raise ValueError('Random Forest (--arch rf) only supports closed-set mode')
    from sklearn.ensemble import RandomForestClassifier

    def get_split(split):
        subset = [r for r in rows if r['split'] == split and r['label'] in seen]
        missing = set(seen) - {r['label'] for r in subset}
        if missing:
            raise ValueError(f'Missing {split} examples for {missing}')
        return extract_rf_features(a.data, subset, seen)

    X_train, y_train = get_split('train')
    X_val, y_val = get_split('val')
    X_test, y_test = get_split('test')

    best_val, best_clf = -1.0, None
    for depth in (10, 20, None):
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=depth, random_state=a.seed, n_jobs=-1
        )
        clf.fit(X_train, y_train)
        val_f1 = metrics(y_val, clf.predict(X_val), len(seen))['macro_f1']
        if val_f1 > best_val:
            best_val = val_f1
            best_clf = clf

    a.out.mkdir(parents=True, exist_ok=getattr(a, 'overwrite', False))
    torch.save(dict(arch='rf', rf_model=best_clf, seen=seen, text_model=''), a.out / 'best.pt')
    total_nodes = int(sum(est.tree_.node_count for est in best_clf.estimators_))
    report = dict(
        args=vars(a),
        protocol=json.loads((a.data / 'protocol.json').read_text(encoding='utf-8')),
        labels=labels,
        seen=seen,
        unseen=[],
        epoch=1,
        val_macro_f1=best_val,
        parameters=total_nodes,
        train_examples=len(y_train),
        closed=metrics(y_test, best_clf.predict(X_test), len(seen)),
    )
    output = json.dumps(report, default=str, indent=2)
    (a.out / 'metrics.json').write_text(output, encoding='utf-8')
    print(output)
    return report


def train(a):
    if a.epochs < 1 or a.batch < 1:
        raise ValueError('Use positive epochs and batch size')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = json.loads((a.data / 'index.json').read_text(encoding='utf-8'))
    labels = sorted({r['label'] for r in rows})
    unseen = sorted(set(a.holdout))
    seen = [c for c in labels if c not in unseen]
    if a.arch == 'rf':
        return train_rf(a, rows, labels, seen, unseen)
    language = a.mode == 'text'
    if unseen and (not language or len(unseen) < 2 or not set(unseen) <= set(labels)):
        raise ValueError(f'Text evaluation needs at least two valid held-out labels: {labels}')
    if len(seen) < 2:
        raise ValueError('Need at least two training classes')

    def loader(split, classes):
        subset = [r for r in rows if r['split'] == split and r['label'] in classes]
        missing = set(classes) - {r['label'] for r in subset}
        if missing:
            raise ValueError(f'Missing {split} examples for {missing}')
        return DataLoader(Clips(a.data, subset, classes), batch_size=a.batch, shuffle=split == 'train')

    training, validation = loader('train', seen), loader('val', seen)
    desc = json.loads(a.prompts.read_text(encoding='utf-8')) if a.prompts else {}

    if language:
        bank, grouped_bank = prototypes(seen, a.text_model, desc, prompt_style=a.prompt_style, return_all=True)
        bank = bank.to(device)
        grouped_bank = [g.to(device) for g in grouped_bank]
    else:
        bank, grouped_bank = None, None

    outputs = bank.shape[1] if language else len(seen)
    net = Encoder(a.arch, outputs).to(device)

    logit_scale = torch.nn.Parameter(torch.log(torch.tensor(15.0, device=device))) if (language and a.learn_temp) else None
    siglip_bias = torch.nn.Parameter(torch.tensor(-5.0, device=device)) if (language and a.loss == 'siglip') else None
    params = (
        list(net.parameters())
        + ([logit_scale] if logit_scale is not None else [])
        + ([siglip_bias] if siglip_bias is not None else [])
    )
    opt = torch.optim.AdamW(params, lr=a.lr)

    a.out.mkdir(parents=True, exist_ok=getattr(a, 'overwrite', False))
    best = -1.0
    for epoch in range(1, a.epochs + 1):
        net.train()
        for x, y in training:
            opt.zero_grad(set_to_none=True)
            if len(y) == 1 and a.arch == 'sensefi-resnet18':
                for layer in net.modules():
                    if isinstance(layer, torch.nn.BatchNorm2d):
                        layer.eval()

            scale = logit_scale.exp().clamp(1.0, 100.0) if logit_scale is not None else 15.0
            if language and a.prompt_style == 'kinematic':
                batch_bank = torch.stack([g[torch.randint(len(g), (1,)).item()] for g in grouped_bank])
            else:
                batch_bank = bank

            logits = scores(net, x.to(device), batch_bank, scale=scale)
            if language and a.loss == 'siglip':
                y_onehot = F.one_hot(y.to(device), num_classes=logits.shape[1]).float() * 2.0 - 1.0
                loss = F.softplus(-y_onehot * (logits + siglip_bias)).mean()
            else:
                loss = F.cross_entropy(logits, y.to(device))

            loss.backward()
            opt.step()

        val_scale = float(logit_scale.exp().clamp(1.0, 100.0).item()) if logit_scale is not None else 15.0
        score = evaluate(net, validation, bank, len(seen), device, scale=val_scale)['macro_f1']
        if score > best:
            best = score
            torch.save(
                dict(
                    arch=a.arch,
                    outputs=outputs,
                    weights=net.state_dict(),
                    seen=seen,
                    epoch=epoch,
                    text_model=a.text_model if language else '',
                    prompt_style=a.prompt_style if language else '',
                    logit_scale=val_scale,
                    descriptions=desc,
                ),
                a.out / 'best.pt',
            )

    ck = torch.load(a.out / 'best.pt', map_location=device, weights_only=True)
    net.load_state_dict(ck['weights'])
    final_scale = ck.get('logit_scale', 15.0)
    report = dict(
        args=vars(a),
        protocol=json.loads((a.data / 'protocol.json').read_text(encoding='utf-8')),
        labels=labels,
        seen=seen,
        unseen=unseen,
        epoch=ck['epoch'],
        val_macro_f1=best,
        parameters=sum(p.numel() for p in net.parameters()),
        train_examples=len(training.dataset),
    )

    if unseen:
        novel = prototypes(unseen, a.text_model, desc, prompt_style=a.prompt_style).to(device)
        report['zsl'] = evaluate(net, loader('test', unseen), novel, len(unseen), device, scale=final_scale)
        order = seen + unseen
        gz, raw_logits, raw_targets = evaluate(
            net, loader('test', order), torch.cat([bank, novel]), len(order), device, scale=final_scale, return_raw=True
        )
        s, u = float(np.mean(gz['recall'][:len(seen)])), float(np.mean(gz['recall'][len(seen):]))
        gz.update(S=s, U=u, H=2 * s * u / (s + u) if s + u else 0.0, order=order)
        gz.update(calibrated_gzsl_metrics(raw_logits / final_scale, raw_targets, len(seen)))
        report['gzsl'] = gz
    else:
        report['closed'] = evaluate(net, loader('test', seen), bank, len(seen), device, scale=final_scale)

    output = json.dumps(report, default=str, indent=2)
    (a.out / 'metrics.json').write_text(output, encoding='utf-8')
    print(output)
    return report


def predict(a):
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    net = Encoder(ck['arch'], ck['outputs']).eval()
    net.load_state_dict(ck['weights'])
    x = np.load(a.clip)
    if x.shape != (32, 128) or not np.isfinite(x).all():
        raise ValueError('Expected a prepared finite [32,128] clip')
    with torch.no_grad():
        output = net(torch.from_numpy(x).float()[None])
    if ck['text_model']:
        labels = a.labels or ck['seen']
        if len(set(labels)) != len(labels) or len(labels) < 2:
            raise ValueError('Supply two or more distinct candidate phrases')
        p_style = ck.get('prompt_style') or 'template'
        bank = prototypes(labels, a.text_model or ck['text_model'], ck['descriptions'], prompt_style=p_style)
        values = (F.normalize(output, dim=1) @ bank.T)[0]
    else:
        if a.labels or a.text_model:
            raise ValueError('A closed-set checkpoint predicts its training labels')
        labels = ck['seen']
        values = output.softmax(dim=1)[0]
    ranked = sorted(zip(labels, values.tolist()), key=lambda pair: -pair[1])
    print(ranked)
    return ranked


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('data', type=Path)
    t.add_argument('out', type=Path)
    t.add_argument('--arch', choices=ARCH, default='temporal')
    t.add_argument('--mode', choices=['closed', 'text'], default='closed')
    t.add_argument('--holdout', nargs='+', default=[])
    t.add_argument('--epochs', type=int, default=25)
    t.add_argument('--seed', type=int, default=17)
    t.add_argument('--batch', type=int, default=16)
    t.add_argument('--lr', type=float, default=0.001)
    t.add_argument('--text-model', default=TEXT)
    t.add_argument('--prompts', type=Path)
    t.add_argument('--prompt-style', choices=['bare', 'template', 'kinematic'], default='kinematic')
    t.add_argument('--loss', choices=['ce', 'siglip'], default='ce')
    t.add_argument('--learn-temp', action='store_true')
    t.add_argument('--overwrite', action='store_true')
    q = sub.add_parser('predict')
    q.add_argument('checkpoint', type=Path)
    q.add_argument('clip', type=Path)
    q.add_argument('--labels', nargs='+')
    q.add_argument('--text-model', help='Equivalent local copy of the same encoder')
    a = p.parse_args(argv)
    return train(a) if a.cmd == 'train' else predict(a)


if __name__ == '__main__':
    main()