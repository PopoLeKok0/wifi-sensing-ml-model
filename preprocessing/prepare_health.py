import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

UT = ['lie down', 'fall', 'walk', 'pick up', 'run', 'sit down', 'stand up']
ALIASES = {'liedown': 'lie down', 'sitdown': 'sit down', 'standup': 'stand up'}
SPLITS = ('train', 'val', 'test')


def compact(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError(f'Expected a finite time-by-feature recording, got {x.shape}')
    # Equal-duration clips on a normalized time axis. Polyphase filtering before downsampling.
    g = gcd(len(x), 128)
    x = resample_poly(x, 128 // g, len(x) // g, axis=0, padtype='line')
    # Average adjacent frequency/features in 32 bins; all supported inputs have >=32.
    if x.shape[1] < 32:
        raise ValueError(f'Expected at least 32 features, got {x.shape[1]}')
    x = np.stack([b.mean(axis=1) for b in np.array_split(x, 32, axis=1)], axis=0)
    return ((x - x.mean()) / max(x.std(), 1e-6)).astype('float32')


def _read_ut_array(path: Path) -> np.ndarray:
    try:
        return np.load(path, mmap_mode='r')
    except ValueError:
        return pd.read_csv(path, header=None, dtype=np.float32).to_numpy()


def _mmfi_labels_path() -> Path:
    cfg = ROOT / 'config' / 'mmfi_labels.json'
    if cfg.is_file():
        return cfg
    return Path(__file__).with_name('mmfi_labels.json')


def recordings(a):
    root = a.root
    if a.dataset == 'csi-har':
        if a.val_user == a.test_user:
            raise ValueError('Validation and test users must differ')
        for p in sorted(root.rglob('*_A.csv')):
            m = re.fullmatch(r'user_(\d+)_sample_(\d+)_([a-zA-Z_ ]+)_A', p.stem, re.I)
            if not m:
                raise ValueError(p)
            user, _, label = m.groups()
            split = 'test' if user == a.test_user else 'val' if user == a.val_user else 'train'
            x = np.loadtxt(p, delimiter=',', ndmin=2)
            if x.shape[1] != 52:
                raise ValueError(f'{p}: expected 52 amplitude columns')
            yield p.stem, split, ALIASES.get(label, label), x
    elif a.dataset == 'mm-fi':
        names = json.loads(_mmfi_labels_path().read_text(encoding='utf-8'))
        for directory in sorted(root.glob('E[0-9][0-9]/S[0-9][0-9]/A[0-9][0-9]/wifi-csi')):
            env, subject, activity, _ = directory.relative_to(root).parts
            remainder = int(subject[1:]) % 5
            split = 'test' if remainder == 0 else 'val' if remainder == 4 else 'train'
            frames = []
            paths = sorted(
                directory.glob('frame*.mat'),
                key=lambda f: int(re.search(r'(\d+)$', f.stem)[1]),
            )
            if not paths:
                raise ValueError(f'No CSI frames in {directory}')
            for path in paths:
                frame = np.asarray(loadmat(path)['CSIamp'], dtype=np.float32)
                if frame.ndim != 3 or frame.shape[:2] != (3, 114):
                    raise ValueError(f'{path}: unexpected CSI shape {frame.shape}')
                finite = np.isfinite(frame)
                count = finite.sum(axis=2)
                level = np.where(finite, frame, 0).sum(axis=2) / np.maximum(count, 1)
                if not count.any():
                    raise ValueError(f'{path}: empty CSI frame')
                level[count == 0] = np.median(level[count > 0])
                frames.append(level.flatten())
            yield f'{env}/{subject}/{activity}', split, names[activity], np.stack(frames)
    elif a.dataset == 'ut-har':
        for split in SPLITS:
            X = _read_ut_array(root / 'data' / f'X_{split}.csv')
            y = _read_ut_array(root / 'label' / f'y_{split}.csv').reshape(-1)
            if len(X) != len(y) or not np.isin(y, range(7)).all():
                raise ValueError('Invalid UT-HAR class IDs or array lengths')
            for i, (x, k) in enumerate(zip(X, y)):
                yield f'{split}_{i}', split, UT[int(k)], x.reshape(250, 90)
    elif a.dataset == 'ntu-har':
        rng = np.random.default_rng(a.split_seed)
        for folder, split in [('train_amp', 'train'), ('test_amp', 'test')]:
            for group in sorted((root / folder).iterdir()):
                paths = sorted(group.glob('*.mat'))
                if not paths:
                    continue
                val = set()
                if split == 'train':
                    if len(paths) < 2:
                        raise ValueError(f'Too few training recordings in {group}')
                    val = set(rng.choice(len(paths), max(1, len(paths) // 5), replace=False))
                for i, p in enumerate(paths):
                    x = loadmat(p)['CSIamp']
                    if x.shape not in ((342, 2000), (3, 114, 2000)):
                        raise ValueError(f'{p}: unexpected NTU amplitude shape {x.shape}')
                    x = x.reshape(3, 114, 2000)[:, :, ::4]
                    yield str(p.relative_to(root)), 'val' if i in val else split, group.name, x.reshape(342, 500).T
    else:
        import h5py
        with (root / 'metadata' / 'sample_metadata.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        by_id = {r.get('id', r.get('sample_id')): r for r in rows}
        if None in by_id or len(by_id) != len(rows):
            raise ValueError('Missing or duplicate metadata IDs')
        paths = set()
        for split, release in zip(SPLITS, [a.train_split, a.val_split, a.test_split]):
            ids = json.loads((root / 'splits' / f'{release}.json').read_text(encoding='utf-8'))
            for key in ids:
                r = by_id[str(key)]
                parts = Path(r['file_path'].replace('\\', '/')).parts
                start = next((i for i, s in enumerate(parts) if s.startswith('sub_')), 0)
                p = (root / Path(*parts[start:])).resolve()
                if not p.is_relative_to(root.resolve()) or p in paths:
                    raise ValueError(f'Duplicate or non-local recording {p}')
                paths.add(p)
                with h5py.File(p, 'r') as f:
                    x = np.asarray(f[a.h5_key]).squeeze()
                if x.ndim != 2:
                    raise ValueError(f'{p}: unexpected CSI shape {x.shape}')
                match = re.search(r'__freq(\d+)', p.stem)
                if a.time_axis == 'auto':
                    width = int(match[1]) if match else None
                    axes = [i for i, n in enumerate(x.shape) if n == width]
                    if len(axes) != 1:
                        raise ValueError(f'{p}: ambiguous {x.shape}; set --time-axis 0 or 1')
                    if axes[0] == 0:
                        x = x.T
                elif a.time_axis == '1':
                    x = x.T
                label = r[a.label_column].strip()
                if not label:
                    raise ValueError(f'Missing label for {key}')
                yield str(key), split, label, x


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset', choices=['csi-har', 'csi-bench', 'ut-har', 'ntu-har', 'mm-fi'])
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--val-user', default='2')
    p.add_argument('--test-user', default='3')
    p.add_argument('--split-seed', type=int, default=17)
    p.add_argument('--train-split', default='train_id')
    p.add_argument('--val-split', default='val_id')
    p.add_argument('--test-split', default='test_id')
    p.add_argument('--label-column', default='label')
    p.add_argument('--h5-key', default='CSI_amps')
    p.add_argument('--time-axis', choices=['auto', '0', '1'], default='auto')
    a = p.parse_args(argv)

    out_path = a.out.resolve()
    if out_path.exists():
        p.error('Choose a new output folder')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stage = out_path.parent / f'.stage_{out_path.name}_{next(tempfile._get_candidate_names())}'
    stage.mkdir()

    try:
        rows, keys = [], set()
        for i, (key, split, label, x) in enumerate(recordings(a)):
            if key in keys:
                raise ValueError(f'Duplicate recording ID {key}')
            keys.add(key)
            name = f'{i:07}.npy'
            np.save(stage / name, compact(x))
            rows.append(dict(file=name, id=key, split=split, label=label))

        counts = {s: sum(r['split'] == s for r in rows) for s in SPLITS}
        if min(counts.values()) == 0:
            raise ValueError(f'Missing split in {a.root}: {counts}')

        (stage / 'index.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
        (stage / 'protocol.json').write_text(
            json.dumps(vars(a), default=str, indent=2), encoding='utf-8'
        )

        for attempt in range(5):
            try:
                stage.rename(out_path)
                break
            except PermissionError:
                if attempt == 4:
                    shutil.copytree(stage, out_path)
                    shutil.rmtree(stage, ignore_errors=True)
                else:
                    time.sleep(0.2 * (attempt + 1))

        print(counts, sorted({r['label'] for r in rows}))
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == '__main__':
    main()