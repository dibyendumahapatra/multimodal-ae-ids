# Multi-Modal Deep Autoencoder for Flow-Based Intrusion Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-f7931e.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official repository and reference implementation for **"Multi-Modal Deep Autoencoder for Flow-Based Intrusion Detection"** (*ICACSDF 2026*, Paper ID 828), by Bhargav Kundu, Dibyendu Mahapatra, Anurag Agasty, Priyanka Roy, and Amrendra Nath Tripathi (KIIT University Bhubaneswar).

* **Paper (PDF):** [Multi_Modal_Deep_Autoencoder_for_Flow_Based_Intrusion_Detection_Final___Copy_.pdf](docs/Multi_Modal_Deep_Autoencoder_for_Flow_Based_Intrusion_Detection_Final___Copy_.pdf)
* **Presentation Slides (PPTX):** [ICACSDF828_ICGU_7slide.pptx](docs/ICACSDF828_ICGU_7slide.pptx)

---

## Overview

Signature-based Intrusion Detection Systems (IDS) fail against novel or **zero-day attacks**, while standard fully supervised models suffer under severe class imbalance and standard LSTMs lose signal when stacked deep.

This project introduces a **two-stage multi-modal framework** combining unsupervised representation learning with supervised ensemble classification:

1. **Multi-Modal Deep Autoencoder (Trained on Benign Traffic Only):**
   - **Static Branch (FFN):** Encodes 27 static flow attributes (`27 → 128 → 64`, ReLU, Dropout `0.3`).
   - **Dynamic Branch (RLSTM → XLSTM):** Encodes 45 temporal flow attributes across sliding windows of length `T = 10` using:
     - **Residual LSTM (RLSTM):** Adds a learnable skip connection (`W_res · x(t)`) and Layer Normalization to prevent signal degradation across stacked recurrent layers.
     - **Extended LSTM (XLSTM):** Scales the forget gate exponentially (`f_exp = σ · exp(α)`) to amplify salient temporal cues.
   - **Fusion & Bottleneck:** Concatenates both 64-D branches (`128-D`) and compresses them into a **30-D latent embedding `z_i`**.
2. **Random Forest Classifier (31-D Feature Space):**
   - Concatenates the **30-D bottleneck embedding `z_i`** with the **1-D MSE reconstruction error `L_i`** into `v_i = [z_i ; L_i] ∈ R^31`.
   - Trains a class-balanced Random Forest (`200` trees, `max_depth=20`, `class_weight='balanced'`) capable of drawing nonlinear boundaries even where attack and benign reconstruction errors overlap.

---

## Architecture

```mermaid
flowchart LR
    Raw["CICIDS2017 Flows (72 Features)"] --> Prep["Preprocessing: Median Impute, 80/20 Split, Train Z-Score, Clip [-10, 10]"]
    Prep --> Static["Static Branch (27-D): FFN 27 → 128 → 64"]
    Prep --> Dynamic["Dynamic Branch (10 × 45): 2× RLSTM → 2× XLSTM → h[-1] (64-D)"]
    Static --> Concat["Concat (128-D)"]
    Dynamic --> Concat
    Concat --> Bottleneck["FC Fusion (128 → 64 → 30) → 30-D Embedding z_i"]
    Bottleneck --> Decoder["Mirror Decoder (XLSTM + RLSTM + FFN)"]
    Decoder --> MSE["Reconstruction Error L_i (MSE)"]
    Bottleneck --> RFInput["31-D Vector v_i = [z_i ; L_i]"]
    MSE --> RFInput
    RFInput --> RF["Random Forest (200 trees, depth=20, balanced)"]
    RF --> Pred["Final Prediction: Benign / Attack"]
```

---

## Dataset: CICIDS2017

Evaluated across the **CICIDS2017** benchmark (~2.5M flow records across 5 days and **15 attack types**, including DoS/DDoS variants, Brute Force, Web Attacks, Infiltration, Botnet, and PortScan).

> **Note:** Raw CICIDS2017 CSV files are not stored in this repository due to GitHub file size limits. Download the dataset from the [Canadian Institute for Cybersecurity (CICIDS2017)](https://www.unb.ca/cic/datasets/ids-2017.html) and place the CSV files inside `data/cicids2017/`.

---

## Key Results

### Progressive Ablation Study (CICIDS2017)

| Version | Configuration | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | FP | FN |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| Version 1 | Single CSV, Mixed AE + Isolation Forest | 81.80 | 7.92 | 46.84 | 0.11 | 928 | 816 |
| Version 2 | Benign-only AE + Isolation Forest | 64.92 | 0.11 | 0.12 | 0.11 | 2,253 | 291 |
| Version 3 | Cleaned + Clipped `[-10, 10]` + MSE Threshold | 85.28 | 37.91 | 99.39 | 48.47 | 3,356 | 5 |
| Version 4 | All CICIDS2017 Files + MSE Threshold | 89.82 | 86.56 | 50.88 | 64.09 | 1,327 | 8,247 |
| **Version 5** | **RLSTM-XLSTM AE + Random Forest (Proposed)** | **97.89** | **91.94** | **96.83** | **94.32** | **588** | **220** |
| Version 6 | Ablation: XLSTM Removed (RLSTM only + RF) | 97.76 | 91.15 | 96.50 | 93.31 | 739 | 220 |

### Comparison with Prior Work

| Method | Dataset | Architecture | Imbalance Handling | Acc (%) | F1 (%) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| El-Kassabi et al. (2023) | Custom Cloud Workflow | LSTM AE + Isolation Forest | Not Addressed | 96.14 | 96.00 |
| Vinayakumar et al. (2019) | CICIDS2017 / KDD | Scalable DNN | Not Addressed | 96.30 | 93.90 |
| **Proposed Method (V5)** | **CICIDS2017 (all files)** | **RLSTM-XLSTM AE + Random Forest** | **Class Weighting (RF)** | **97.89** | **94.32** |

---

## Project Structure

```text
multimodal-ae-ids/
├── docs/               # Research paper PDF & ICACSDF 2026 presentation slides
├── src/
│   ├── config.py       # Architecture & training hyperparameters (Table IV)
│   ├── preprocess.py   # Median imputation, stratified split, train-only z-score, clipping, T=10 windows
│   ├── model.py        # Static FFN, RLSTM, XLSTM, Fusion Bottleneck & Mirror Decoder
│   └── train.py        # Two-stage training (Benign-only AE + 31-D Random Forest) & evaluation
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── LICENSE
```

---

## Quickstart

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run a quick end-to-end synthetic demo (no dataset download required):**
   ```bash
   python -m src.train --demo --epochs 5
   ```

3. **Train on CICIDS2017 CSV files:**
   ```bash
   python -m src.train --data-dir data/cicids2017 --epochs 50
   ```

4. **Run the Version 6 ablation (RLSTM only, without XLSTM):**
   ```bash
   python -m src.train --data-dir data/cicids2017 --no-xlstm
   ```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{kundu2026multimodal,
  title     = {Multi-Modal Deep Autoencoder for Flow-Based Intrusion Detection},
  author    = {Kundu, Bhargav and Mahapatra, Dibyendu and Agasty, Anurag and Roy, Priyanka and Tripathi, Amrendra Nath},
  booktitle = {ICACSDF 2026},
  year      = {2026}
}
```
