import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

SPLITS = ('train', 'val', 'test')
DEFAULT_SOURCES = ['prepared/ut-har', 'prepared/csi-har', 'prepared/ntu-har']
DEFAULT_OUT = 'prepared/union11'


def build_union(sources, out_dir, overwrite=False):
    out_path = Path(out_dir).resolve()
    if out_path.exists():
        if overwrite:
            shutil.rmtree(out_path)
        else:
            raise FileExistsError(f'Output directory already exists: {out_path}')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stage = out_path.parent / f'.stage_{out_path.name}_{next(tempfile._get_candidate_names())}'
    stage.mkdir()

    try:
        rows = []
        source_labels = []
        idx = 0
        for src in sources:
            src_path = Path(src)
            index_file = src_path / 'index.json'
            if not index_file.is_file():
                raise FileNotFoundError(f'Missing prepared dataset index: {index_file}')
            src_rows = json.loads(index_file.read_text(encoding='utf-8'))
            source_labels.append(str(src))
            for r in src_rows:
                clip_src = src_path / r['file']
                if not clip_src.is_file():
                    raise FileNotFoundError(f'Missing clip file: {clip_src}')
                clip_dst_name = f'{idx:07d}.npy'
                shutil.copy2(clip_src, stage / clip_dst_name)
                rows.append(
                    {
                        'file': clip_dst_name,
                        'id': f"{src_path.name}:{r.get('id', idx)}",
                        'split': r['split'],
                        'label': r['label'],
                        'source': str(src),
                    }
                )
                idx += 1

        counts = {s: sum(r['split'] == s for r in rows) for s in SPLITS}
        labels = sorted({r['label'] for r in rows})
        protocol = {
            'sources': source_labels,
            'total_clips': len(rows),
            'labels': labels,
        }
        (stage / 'index.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
        (stage / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')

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

        print(f'Built {out_dir}: {counts}, classes={labels}')
        return counts, labels
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', nargs='+', default=DEFAULT_SOURCES)
    p.add_argument('--out', type=Path, default=Path(DEFAULT_OUT))
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args(argv)
    build_union(a.sources, a.out, overwrite=a.overwrite)


if __name__ == '__main__':
    main()