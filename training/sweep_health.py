import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('datasets', nargs='+', type=Path)
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 23, 41])
    p.add_argument(
        '--models',
        nargs='+',
        default=['rf', 'mlp', 'gru', 'cnn', 'sensefi-lenet', 'sensefi-resnet18', 'temporal-no-delta', 'temporal'],
    )
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=16)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    health_script = str(ROOT / 'training' / 'health.py')
    with (a.out / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset', 'arch', 'seed', 'best_epoch', 'parameters', 'accuracy', 'macro_f1'])
        for index, root in enumerate(a.datasets):
            for arch in a.models:
                for seed in a.seeds:
                    run = a.out / f'{index}-{root.name}-{arch}-{seed}'
                    subprocess.run(
                        [
                            sys.executable,
                            health_script,
                            'train',
                            str(root),
                            str(run),
                            '--arch',
                            arch,
                            '--epochs',
                            str(a.epochs),
                            '--batch',
                            str(a.batch),
                            '--seed',
                            str(seed),
                        ],
                        check=True,
                    )
                    r = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
                    writer.writerow([
                        str(root),
                        arch,
                        seed,
                        r['epoch'],
                        r['parameters'],
                        r['closed']['accuracy'],
                        r['closed']['macro_f1'],
                    ])
                    f.flush()


if __name__ == '__main__':
    main()