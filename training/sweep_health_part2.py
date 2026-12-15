import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SPLITS = {
    'split1_safety': ['fall', 'pick up', 'box'],
    'split2_locomotion': ['walk', 'run', 'circle'],
    'split3_posture': ['lie down', 'sit down', 'stand up'],
}


def default_configs(prompts_path: Path, include_openclip: bool = True, include_random: bool = True):
    cfgs = [
        (
            'minilm_bare_ce',
            ['--text-model', 'sentence-transformers/all-MiniLM-L6-v2', '--prompt-style', 'bare', '--loss', 'ce'],
        ),
        (
            'minilm_template_ce',
            ['--text-model', 'sentence-transformers/all-MiniLM-L6-v2', '--prompt-style', 'template', '--loss', 'ce'],
        ),
        (
            'minilm_kinematic_ce',
            [
                '--text-model',
                'sentence-transformers/all-MiniLM-L6-v2',
                '--prompt-style',
                'kinematic',
                '--loss',
                'ce',
                '--prompts',
                str(prompts_path),
            ],
        ),
        (
            'minilm_kinematic_siglip',
            [
                '--text-model',
                'sentence-transformers/all-MiniLM-L6-v2',
                '--prompt-style',
                'kinematic',
                '--loss',
                'siglip',
                '--learn-temp',
                '--prompts',
                str(prompts_path),
            ],
        ),
    ]
    if include_openclip:
        cfgs.append(
            (
                'openclip_kinematic_siglip',
                [
                    '--text-model',
                    'openclip:ViT-B-32:laion2b_s34b_b79k',
                    '--prompt-style',
                    'kinematic',
                    '--loss',
                    'siglip',
                    '--learn-temp',
                    '--prompts',
                    str(prompts_path),
                ],
            )
        )
    if include_random:
        cfgs.append(
            (
                'random_lower_bound',
                ['--text-model', 'random:384', '--prompt-style', 'bare', '--loss', 'ce'],
            )
        )
    return cfgs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path, help='Prepared dataset directory (e.g., prepared/union11)')
    p.add_argument('out', type=Path, help='Output sweep directory')
    p.add_argument('--seeds', type=int, nargs='+', default=[17, 23, 41])
    p.add_argument('--splits', nargs='+', default=['split1_safety'], choices=list(DEFAULT_SPLITS.keys()))
    p.add_argument('--arch', default='temporal')
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--prompts', type=Path, default=ROOT / 'config' / 'kinematic_prompts.json')
    p.add_argument('--skip-openclip', action='store_true')
    p.add_argument('--skip-random', action='store_true')
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    health_script = str(ROOT / 'training' / 'health.py')
    configs = default_configs(
        a.prompts,
        include_openclip=not a.skip_openclip,
        include_random=not a.skip_random,
    )

    summary_path = a.out / 'summary_part2.csv'
    with summary_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'dataset',
            'split',
            'config',
            'seed',
            'zsl_bal_acc',
            'gzsl_S',
            'gzsl_U',
            'gzsl_H',
            'H_calibrated',
            'AUSUC',
            'best_gamma',
        ])
        for split_name in a.splits:
            holdout = DEFAULT_SPLITS[split_name]
            for cfg_name, cfg_args in configs:
                for seed in a.seeds:
                    run_dir = a.out / f'{split_name}-{cfg_name}-{seed}'
                    cmd = [
                        sys.executable,
                        health_script,
                        'train',
                        str(a.data),
                        str(run_dir),
                        '--arch',
                        a.arch,
                        '--mode',
                        'text',
                        '--holdout',
                        *holdout,
                        '--epochs',
                        str(a.epochs),
                        '--batch',
                        str(a.batch),
                        '--lr',
                        str(a.lr),
                        '--seed',
                        str(seed),
                        *cfg_args,
                    ]
                    subprocess.run(cmd, check=True)
                    r = json.loads((run_dir / 'metrics.json').read_text(encoding='utf-8'))
                    gz = r['gzsl']
                    writer.writerow([
                        a.data.name,
                        split_name,
                        cfg_name,
                        seed,
                        r['zsl']['balanced_accuracy'],
                        gz['S'],
                        gz['U'],
                        gz['H'],
                        gz['H_calibrated'],
                        gz['AUSUC'],
                        gz['best_gamma'],
                    ])
                    f.flush()


if __name__ == '__main__':
    main()