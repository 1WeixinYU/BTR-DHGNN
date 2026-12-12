# BTR-DHGNN: Reliability-Aware Evidence Fusion with Direction-Aware Role Modeling for Illicit Bitcoin Address Detection

Official implementation of BTR-DHGNN, submitted to *Scientific Reports*.

BTR-DHGNN is a transductive dual-branch heterogeneous graph neural network for
illicit Bitcoin address detection on Elliptic++: a behavior branch encodes
standardized address statistics with robust deviations from the licit training
population; a direction-aware relation branch reconstructs each address from
transaction counterparties while separating input/output roles; stochastic
relation views supervise a stability predictor that conditions node-level
gating, and an interaction head fuses both evidence sources.

## Repository structure

```
BTR-DHGNN/
├── models_new/        # Model and training implementation
│   ├── btr_mvcl.py    #   BTR-DHGNN model definition
│   ├── training.py    #   run_btr_experiment(): full training/eval driver
│   └── ...            #   supporting modules
├── scripts_new/       # Entry points and experiment suite
│   ├── train_btr_mvcl.py            # CLI: train one configuration
│   ├── run_btr_experiment_suite.py  # ablation/sensitivity suite definitions
│   ├── prepare_btr_graph.py         # build the heterogeneous graph from raw CSVs
│   └── ...
├── src/bitguard/      # Configuration and utility helpers
├── configs_new/       # YAML configurations (all experiments in the paper)
│   ├── reviewer2/full_seed42.yaml   # main model, seed 42
│   ├── loss_ablation/               # loss variants, seed 42
│   └── repro_*.yaml                 # loss ablation, seeds 52/62/72/82
└── results/
    └── loss_multiseed/   # per-seed results for the loss ablation
        ├── loss_multiseed_results.csv   # precision/recall/F1/AP per variant+seed
        └── loss_multiseed_summary.json  # mean ± std vs archived seed-42 run
```

## Environment

- Python 3.10
- PyTorch 2.6.0 + CUDA 12.4
- torch_geometric 2.6.1, pyg_lib 0.4.0 (pt26cu124 wheel)
- pandas, scikit-learn, scipy, pyarrow, PyYAML, tqdm, psutil, requests

## Data

Download the Elliptic++ dataset (wallets_features.csv, wallets_classes.csv,
AddrTx_edgelist.csv, TxAddr_edgelist.csv) from the official repository:
https://github.com/git-disl/EllipticPlusPlus

Place the CSV files under `data/raw/` and build the graph:

```bash
PYTHONPATH=src python -m scripts_new.prepare_btr_graph --config configs_new/data_btr_fixed_70_30.yaml
```

This produces `outputs_new/data/btr_actor_transaction_graph.pt` (822,942
address nodes, 202,804 transaction nodes).

## Training

Train the main model (seed 42):

```bash
PYTHONPATH=src python -m scripts_new.train_btr_mvcl --config configs_new/reviewer2/full_seed42.yaml
```

Loss-function ablation variants (one run each; repeat with seeds 52, 62, 72, 82):

```bash
PYTHONPATH=src python -m scripts_new.train_btr_mvcl --config configs_new/loss_ablation/loss_ablation_ce_seed42.yaml
PYTHONPATH=src python -m scripts_new.train_btr_mvcl --config configs_new/loss_ablation/loss_ablation_focal_seed42.yaml
PYTHONPATH=src python -m scripts_new.train_btr_mvcl --config configs_new/loss_ablation/loss_ablation_cbfocal_seed42.yaml
```

Reference hardware: NVIDIA RTX 4090 (24 GB); ~35 min per 100-epoch run.

## Key settings

- Fixed 70%/30% file-order transductive split (185,747 train / 79,607 test);
  threshold 0.5; no threshold tuning on test.
- Main objective: plain cross-entropy (three heads) + auxiliary terms
  (view consistency 0.10, cross-source alignment 0.05, stability 0.10,
  deep supervision 0.25/0.25). Class weighting studied as an ablation.
- Five-seed results for all primary comparisons (42, 52, 62, 72, 82).

## Results

Per-seed loss-ablation results are in `results/loss_multiseed/`. Five-seed
means (± std): CE 0.9408 ± 0.0043 F1 / 0.9825 ± 0.0020 AP; focal loss
0.9371 ± 0.0048 / 0.9813 ± 0.0040; class-balanced focal loss
0.9373 ± 0.0068 / 0.9822 ± 0.0018. Main-model five-seed results on the fixed
test split: F1 0.9402 ± 0.0046, AP 0.9829 ± 0.0027.

## Reference

If you use this code, please cite the manuscript and the Elliptic++ dataset
paper (Elmougy, S. & Liu, L., KDD 2023).

## License

Released for research purposes.
