"""Small reproducible stratified subset of official FallDetection splits, using public Kaggle files."""
import argparse
import csv
import json
import random
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

BASE = 'https://api.kaggle.com/v1/datasets/download/guozhenjennzhu/csi-bench/'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--per-class',type=int,default=8)
    p.add_argument('--seed',type=int,default=17)
    a = p.parse_args()
    if a.per_class < 1:
        p.error('per-class must be positive')
    root = a.out
    def fetch(name):
        dest = root/name
        if dest.exists():
            return dest
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix(dest.suffix+'.part')
        for attempt in range(3):
            try:
                with urlopen(BASE+quote('FallDetection/'+name,safe=''),timeout=60) as response, tmp.open('wb') as f:
                    shutil.copyfileobj(response,f)
                tmp.replace(dest)
                return dest
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    with fetch('metadata/sample_metadata.csv').open(encoding='utf-8-sig') as f:
        rows = {r['id']:r for r in csv.DictReader(f)}
    rng = random.Random(a.seed)
    for split in ['train_id','val_id','test_id']:
        ids = json.loads(fetch('splits/'+split+'.json').read_text())
        groups = defaultdict(list)
        for key in ids:
            groups[rows[key]['label']].append(key)
        chosen = [k for label in sorted(groups) for k in rng.sample(sorted(groups[label]),min(len(groups[label]),a.per_class))]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch,[rows[k]['file_path'].removeprefix('./') for k in chosen]))
        (root/'splits'/f'pilot_{split}.json').write_text(json.dumps(chosen))
        print(split,len(chosen),dict((k,len(v)) for k,v in groups.items()),flush=True)
if __name__ == '__main__':
    main()
