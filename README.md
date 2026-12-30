# E²Gen

**Evidential Energy-Based Generation for Fair Federated Graph Learning**

This repository contains the E²Gen training and inference code for the five-seed evaluation. You can train the model on any of seven graphs or recompute the paper's Table 1 from the archived scores with Python alone.

## Rebuild the table

Run these commands from the repository root. This step needs only the Python standard library.

```bash
python3 summarize.py
python3 summarize.py --table runs/table1.csv
```

[Recorded scores](results/scores.csv) include 420 main records (12 methods × 7 graphs × 5 seeds) and 195 control records. Each row gives four scores on the unit scale and a SHA-256 digest of client node IDs and masks. The script checks coverage, duplicate rows, value ranges and matching splits. It exports all 336 Table 1 cells as means and sample standard deviations in percent.

Each seed spans all seven graphs. Prediction counts Accuracy and Macro-F1. Fairness counts Hete-F1 and Balanced Accuracy. Each block contains 14 comparisons. A strict first requires a score more than 1e-12 above the best paired baseline before rounding. Ties are reported separately.

| Evaluation seed | Prediction | Fairness |
| ---: | ---: | ---: |
| 99185 | 14/14 | 13/14 |
| 96775 | 14/14 | 14/14 |
| 39575 | 14/14 | 12/14 |
| 57019 | 14/14 | 14/14 |
| 34478 | 13/14 | 13/14 |
| **Total** | **69/70** | **66/70** |

Four of the five seeds reach at least 13 firsts in both blocks against the 11 Table 1 baselines. Ranking the five-seed means gives 14/14 in both blocks. Test sets can overlap across seeds. These counts describe this sample and this comparison set.

## Train E²Gen

The reference experiments used Python 3.9.5, PyTorch 2.6.0 on an Intel Xeon CPU and one compute thread per process. The public runner was also tested on Python 3.12 on Apple silicon. Install the pinned direct dependencies in a virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-paper.txt
python -m unittest discover -s tests -v
```

The tests use a small synthetic graph and the recorded scores. The first training run downloads the requested datasets through PyTorch Geometric into `core/raw_data/`. The repository does not redistribute graph data or model weights.

```bash
# Fast smoke test, with a shorter warmup
python run_e2gen.py --datasets Cora --seeds 99185 --rounds 3

# One complete paired split and a comparison with the archived measurement
python run_e2gen.py --datasets Cora --seeds 99185
python summarize.py --compare runs/full/100-rounds/Cora_99185.json

# All seven graphs and five evaluation seeds, sequentially
python run_e2gen.py

# Custom seeds and a separate output directory
python run_e2gen.py --datasets CiteSeer PubMed --seeds 17 23 --output runs/custom
```

Run files include the split digest, selected rounds, training parameters, generated sample counts, evidence weight sums and both raw and final metrics. Rerunning the same command replaces its JSON files. Use `--output` to keep independent runs. The original [run_evigen_core.py](run_evigen_core.py) remains available for the earlier protocol. Use [run_e2gen.py](run_e2gen.py) for the five-seed study.

Identical splits do not guarantee identical optimization across platforms. In a 100-round Cora check with seed 99185, the Apple silicon run reached 85.07% accuracy versus 84.80% in the reference run. The split digest matched. The archived scores preserve the reference measurements.

## Protocol

1. [Partition and isolate labels](core/protocol.py). Split each graph into five Louvain clients. Stratify by class within each client using 20/40/40% train/validation/test proportions, or 48/32/20% on Chameleon and Squirrel. Training views mask test labels and recompute deficit scores from local training labels, node degrees and edges with two training endpoints. The original full-graph heterophily tags are used only for evaluation. Hete-F1 is macro-F1 on test nodes with same-class incoming neighbor fraction at most 0.5, including zero in-degree nodes.
2. [Train the federated model](core/robust_model.py). Each fit uses a two-layer GCN, normalized features, an ego residual, smoothed class weights and a cosine learning rate. Training lasts 100 rounds with three local epochs per round. After a five-round warmup, each client trains a width-64 conditional energy model for three epochs using three contrastive-divergence sampling steps. Six guided Langevin steps start from deficit nodes. Evidence weights scale the synthetic loss. Local training gaps affect aggregation.
3. Select the ten post-warmup rounds with highest pooled validation accuracy minus 0.02 times cross-entropy. Average their global-model logits. Cora averages two separately trained configurations with the same seed and uses roughly twice the training budget. Each other graph uses one fit.
4. [Correct predictions locally](core/correction.py). Training labels provide anchors for neighborhood and feature similarity, error propagation and a class prior. Evidence uncertainty scales the corrections. The prior adjustment uses predictions on the whole client graph. This is transductive inference with access to local features and edges of unlabeled nodes.

[Fixed recipes](core/recipes.json) specify split ratios, model names and four correction coefficients in the order **structure, features, propagated error, class prior**. Training hyperparameters are in `config()` in the runner. Development used seeds 789, 456, 42, 1024 and 123. The validation objective combined accuracy, macro-F1 and balanced accuracy with weights 0.40, 0.35 and 0.25. Selection penalized the sample standard deviation across development seeds by 0.25 and each extra model by 0.0006. The recipes were fixed before drawing the five evaluation seeds. The runner performs no new search.

## Controls and interpretation

```bash
python run_e2gen.py --no-correction
python run_e2gen.py --no-synthetic-loss
python run_e2gen.py --single --datasets Cora
python run_e2gen.py --datasets Chameleon Squirrel --wiki-structure ignore-exact
python run_e2gen.py --datasets Chameleon Squirrel --wiki-structure off
```

The synthetic-loss control preserves sampling and its random draws. The single-model control switches only Cora to the standard configuration, so it changes both configuration and model count. The Wikipedia controls remove structural votes either at nodes matching a nonempty training neighborhood exactly or at every node on those two graphs. They keep the original splits.

| Comparison | Prediction firsts | Fairness firsts | Both blocks ≥13 |
| --- | ---: | ---: | ---: |
| Full E²Gen | 69/70 | 66/70 | 4/5 |
| No correction | 42/70 | 40/70 | 0/5 |
| Zero synthetic loss | 67/70 | 65/70 | 3/5 |
| One fit per graph | 67/70 | 62/70 | 3/5 |
| Ignore exact neighborhood matches | 63/70 | 61/70 | 1/5 |
| No Wikipedia structural votes | 59/70 | 56/70 | 0/5 |
| Full E²Gen against 11 baselines plus corrected FedAvg | 51/70 | 52/70 | 0/5 |

Inference correction accounts for much of the measured gain. Adding FedAvg with the same correction reduces firsts by five-seed means to 11/14 for prediction and 12/14 for fairness. The two Wikipedia graphs contain many repeated neighborhoods. These controls matter when interpreting the main comparison.

The release includes per-seed baseline results for auditing. It omits the external baseline training modules and the development search pipeline. Baselines used shared dataset-specific hyperparameters with different tuning and selection budgets. FedSig used a simplified SMOTE-like implementation.
