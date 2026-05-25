# MSF-LGBM: Multi-Granularity Statistical Features for Encrypted Traffic Threat Detection

This repository contains the implementation of MSF-LGBM, a method for encrypted traffic threat detection using dual adaptive multi-granularity statistical features and LightGBM classifier.

## Paper

Based on the paper: **"基于自适应多粒度统计特征的加密流量威胁检测方法"**

## Datasets

The experiments use three public datasets:
- CIC-IDS-2017
- CSE-CIC-IDS-2018
- UNSW-NB15

Download from:
- CIC-IDS-2017: https://www.unb.ca/cic/datasets/ids2017.html
- CSE-CIC-IDS-2018: https://www.unb.ca/cic/datasets/ids2018.html
- UNSW-NB15: https://www.unsw.adfa.edu.au/unsw-cyber-cybersecurity/unsw-nb15-dataset/

## Structure

```
MSF-LGBM/
├── msf_lgbm.py                    # Main method implementation
├── experiments/                   # All experimental scripts
│   ├── exp01_rf_baseline.py       # RF baseline (6-dim)
│   ├── exp02_transformer_seq.py   # Transformer-Seq (6-dim sequence)
│   ├── exp03cnn_lstm.py           # CNN-LSTM
│   ├── exp_transformer_78.py     # Transformer-78 (78-dim sequence)
│   ├── exp_mlp_912.py             # MLP-912 (same feature space)
│   ├── exp_tabnet_912.py          # TabNet (same feature space)
│   ├── exp_baseline_xgboost.py    # XGBoost (same feature space)
│   ├── exp_baseline_rf78.py       # RF-78 (78-dim flattened)
│   ├── exp_ablation_stats.py      # Figure 3: statistical combinations
│   ├── exp_ablation_redundancy.py # Feature redundancy analysis
│   ├── exp_ablation_robustness.py # Figure 4: training size robustness
│   ├── exp_domain_adaptation.py   # Table 3: domain adaptation
│   ├── exp_cross_domain.py        # Cross-dataset zero-shot
│   ├── exp_edge_benchmark.py      # Edge deployment latency
│   ├── exp_hyperparameter_gridsearch.py # Hyperparameter tuning
│   ├── exp_multiclass.py          # Multi-class classification
│   ├── exp_shap_interaction.py    # SHAP importance (Figure 2)
│   ├── exp_mutual_info.py         # Mutual information analysis
│   ├── exp_longtail_analysis.py   # Long-tail distribution
│   ├── exp_skew_tau_sensitivity.py # Skewness threshold sensitivity
│   ├── exp_concept_drift.py       # Concept drift validation
│   ├── exp_noise_robustness.py    # Noise robustness
│   ├── exp_wasserstein_domain.py  # Wasserstein distance
│   ├── exp_zero_day.py            # Zero-day attack analysis
│   ├── exp_mcnemar_test.py        # McNemar test
│   ├── exp_genetic_search.py      # Genetic algorithm verification
│   └── exp_tsfresh_catch22.py    # Comparison with TSFresh/Catch22
└── figures/                       # Pre-generated figures
    └── fig_framework.py          # Generate Figure 1
```

## Requirements

```
pip install -r requirements.txt
```

## Usage

1. Download datasets to `data/` directory
2. Run experiments:
```bash
python experiments/msf_lgbm.py
```

## Results

The experimental results can be reproduced as reported in the paper. Key results:
- CIC-IDS-2017: F1 = 0.9735
- CSE-CIC-IDS-2018: F1 = 0.9611
- UNSW-NB15: F1 = 0.9341