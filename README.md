# SenseFi-Health: Wi-Fi CSI Human Activity Recognition & Open-Vocabulary Learning

This repository implements closed-set classification and open-vocabulary / zero-shot learning (ZSL/GZSL) experiments for Wi-Fi CSI-based human activity recognition and fall detection across four public datasets (`CSI-HAR`, `CSI-Bench`, `UT-HAR`, and `NTU-HAR`).

---

## 1. Environment Setup

Install PyTorch along with the required text-encoder and utility packages:

```bash
pip install torch numpy scipy pandas scikit-learn h5py tqdm gdown
pip install sentence-transformers open_clip_torch
```

---

## 2. Dataset Preparation

Create a `Data/` directory in the project root, download and extract the four raw datasets, and run `prepare_health.py` to generate standardized splits under `prepared/`.

### 2.1 CSI-HAR
1. Clone the repository into `Data/CSI-HAR`:
   ```bash
   git clone --depth 1 [https://github.com/elektrische-schafen/CSI-HAR-Database](https://github.com/elektrische-schafen/CSI-HAR-Database) Data/CSI-HAR
   ```
2. Preprocess the dataset:
   ```bash
   python prepare_health.py csi-har Data/CSI-HAR prepared/csi-har
   ```
   - **Splits:** `{'train': 140, 'val': 140, 'test': 140}`
   - **Classes (7):** `['bend', 'fall', 'lie down', 'run', 'sit down', 'stand up', 'walk']`

### 2.2 CSI-Bench (Fall Detection)
1. Download the dataset from [Kaggle (CSI-Bench)](https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench) and extract `FallDetection.zip` into `Data/CSI-Bench/FallDetection/`:
   ```bash
   unzip Data/FallDetection.zip -d Data/CSI-Bench/FallDetection/
   ```
2. Preprocess the dataset:
   ```bash
   python prepare_health.py csi-bench Data/CSI-Bench/FallDetection prepared/csi-bench-falldetection
   ```
   - **Splits:** `{'train': 4690, 'val': 1005, 'test': 1005}`
   - **Classes (2):** `['Fall', 'Nonfall']`

### 2.3 UT-HAR
1. Download `archive.zip` from [Google Drive](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt) and extract it so `data/` and `label/` reside under `Data/UT_HAR/`:
   ```bash
   unzip archive.zip -d Data/UT_HAR/
   ```
2. Preprocess the dataset:
   ```bash
   python prepare_health.py ut-har Data/UT_HAR prepared/ut-har
   ```
   - **Splits:** `{'train': 3977, 'val': 496, 'test': 500}`
   - **Classes (7):** `['fall', 'lie down', 'pick up', 'run', 'sit down', 'stand up', 'walk']`

### 2.4 NTU-HAR (NTU-Fi_HAR)
1. Download `NTU-Fi_HAR.zip` from [Google Drive](https://drive.google.com/drive/folders/1R0R8SlVbLI1iUFQCzh_mH90H_4CW2iwt) (or via `gdown`) and extract it into `Data/NTU-Fi_HAR/`:
   ```bash
   gdown 1DszE7byFzlpyI9gZvmVn51fTr8L1iZaI -O Data/NTU-Fi_HAR.zip
   unzip Data/NTU-Fi_HAR.zip -d Data/
   ```
2. Preprocess the dataset:
   ```bash
   python prepare_health.py ntu-har Data/NTU-Fi_HAR prepared/ntu-har
   ```
   - **Splits:** `{'train': 750, 'val': 186, 'test': 264}`
   - **Classes (6):** `['box', 'circle', 'clean', 'fall', 'run', 'walk']`

---

## 3. Running Experiments

### Part 1: Closed-Set Benchmark & Ablation Studies

Run the main benchmark sweep across all four datasets, seven model architectures, and three random seeds (`17`, `23`, `41`):

```bash
python training/sweep_health.py runs/part1_matrix \
  prepared/csi-har prepared/ut-har prepared/ntu-har prepared/csi-bench-falldetection \
  --models mlp gru cnn sensefi-lenet sensefi-resnet18 temporal-no-delta temporal \
  --seeds 17 23 41
```

Run the architectural ablation experiments (`temporal-no-dilation` and `temporal-avg-only`):

```bash
python training/sweep_health.py runs/part1_ablation \
  prepared/csi-har prepared/ut-har prepared/ntu-har prepared/csi-bench-falldetection \
  --models temporal-no-dilation temporal-avg-only \
  --seeds 17 23 41
```

### Part 2: Open-Vocabulary / Zero-Shot Recognition (`union11`)

1. **Build the merged 11-class dataset (`union11`)** combining `ut-har`, `csi-har`, and `ntu-har`:
   ```bash
   python training/build_union.py
   ```
   - **Splits:** `{'train': 4867, 'val': 822, 'test': 904}`
   - **Classes (11):** `['bend', 'box', 'circle', 'clean', 'fall', 'lie down', 'pick up', 'run', 'sit down', 'stand up', 'walk']`

2. **Run the full Part 2 ZSL / GZSL sweep:**
   ```bash
   python training/sweep_health_part2.py prepared/union11 runs/part2_union11 --seeds 17 23 41
   ```

3. **Run the random text-embedding lower-bound baseline (optional):**
   ```bash
   for s in 17 23 41; do
     python training/health.py train prepared/union11 runs/part2_union11/split1_safety-random-$s \
       --arch temporal --mode text --holdout "fall" "pick up" "box" \
       --text-model random:384 --prompt-style bare --loss ce --epochs 25 --seed $s
   done
   ```

---

## 4. Outputs

- Individual run logs, checkpoints, and evaluation metrics (`metrics.json`, including accuracy, macro-F1, confusion matrices, ZSL/GZSL $S$, $U$, $H$, $H^*$, and $\text{AUSUC}$) are saved under `runs/`.
- Aggregated Part 2 sweep results are written to `runs/part2_union11/summary_part2.csv`.

## 5.Acknowledgments

This project is built upon [WiFi-CSI-Sensing-Benchmark](https://github.com/xyanchen/wifi-csi-sensing-benchmark). We thank the authors for making their code publicly available.

If you find this work useful, please also consider citing their original paper:
```bibtex
@article{yang2023benchmark,
  title={SenseFi: A Library and Benchmark on Deep-Learning-Empowered WiFi Human Sensing},
  author={Yang, Jianfei and Chen, Xinyan and Wang, Dazhuo and Zou, Han and Lu, Chris Xiaoxuan and Sun, Sumei and Xie, Lihua},
  journal={Patterns},
  volume={4},
  number={3},
  publisher={Elsevier},
  year={2023}
}