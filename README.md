# SI-ChainFL

Core code of **SI-ChainFL** (Shapley-incentivized, blockchain-assisted federated learning) with the
**TaskGate** aggregation weight, for rare-event-aware traffic / passenger-flow forecasting on
**PEMS03** and **HSR-105** (Chengdu East high-speed rail).

The repository contains the method implementation, the default hyper-parameters, the PEMS03
dataset and the runners of the main experiments. The HSR-105 data are not included (see Data).
Experiment outputs are not included.

## Repository layout

| File | Content |
|---|---|
| `config.py` | All command-line options and their default values (hyper-parameters) |
| `data.py` | Graph forecasting data: station / sensor clients, ego sub-graph samples, quality and summary vectors |
| `hsr105_data.py`, `hsr105_fl.py` | HSR-105 data loader (chronological split, calendar + weather channels) and FL wrapper |
| `rare_event_data.py` | Rare-event labels for PEMS03 (natural robust-z rule or reproducible predictable synthetic events) |
| `models.py` | STGCN forecaster (regression head + rare-event head) |
| `shapley.py`, `predictable_rare_utility.py`, `shapley_regression.py` | Multi-objective Shapley contribution estimation (accuracy / diversity / quality utilities) |
| `chain.py` | Stake-weighted validator voting, threshold commit and block creation |
| `fl.py`, `rare_event_experiment.py`, `rare_event_calibration.py` | Federated training loop, baselines, attacks (FR / PA) and rare-event evaluation |
| `trust_anchored_sichainfl.py`, `trust_weight_audit.py` | Trust-soft TaskGate weight of SI-ChainFL+TaskGate |
| `run_*.py`, `scripts/run_hsr105_table2.py` | Experiment runners (see below) |
| `experiments.py`, `pa90_metric_provenance.py`, `report_pa90_task_gate_test.py` | Helpers imported by the runners |
| `MANIFEST.txt` | SHA-256 of every file as exported from the experiment server |

## Installation

```bash
pip install -r requirements.txt
```

A CUDA GPU is expected (`--device cuda:0` is the default of every runner).

## Data

Datasets are read from `data/`.

**PEMS03** (`data/PEMS03.npz`): traffic flow of 358 detectors of Caltrans PeMS District 3,
2018-09-01 to 2018-11-30, 5-minute interval (STSGCN release). The road-network edge file
`PEMS03.csv` is not shipped; in that case `data.py` builds the graph from the Pearson correlation
of the training-period flow, which is the configuration used for the reported results.

**HSR-105**: daily passenger flow from a high-speed rail station to 105 destination stations,
2023-01-01 to 2024-12-31, with calendar metadata, daily weather and a correlation-based proxy graph.
**The HSR-105 data are not publicly available due to data confidentiality.** The PEMS03 results
can be reproduced with this repository. To run the HSR-105 pipeline on data of the same format,
place the following files under `data/` (file names are set in `FILES` of `hsr105_data.py`):

| Key in `FILES` | Format |
|---|---|
| `flow` | column `date` (daily, 2023-01-01 to 2024-12-31) + one column per station (105) |
| `metadata` | columns `date`, `is_spring_transport`, `is_holiday`, `source_type`, same rows as `flow` |
| `weather` | column `date` + the variables in `WEATHER_FEATURES` and `WIND_DIRECTION`, same rows as `flow` |
| `adjacency`, `adjacency_norm` | 105 x 105 symmetric matrix, station names as index and header, self-loop 1 (raw) |
| `station_order` | columns `node_id` (0..104) and `station`, in the column order of `flow` |

`python scripts/run_hsr105_table2.py --validate` checks these files before training.

## Task definition

Both datasets are used for single-step spatio-temporal regression on a graph. A sample is the ego
sub-graph of a centre node and its 4 most strongly connected neighbours; the model predicts the
normalised flow of the centre node at the next step, plus the probability that the target step is
a rare event (auxiliary head).

| | PEMS03 | HSR-105 |
|---|---|---|
| Node features | flow + time-of-day / day-of-week sin-cos (5) | flow + calendar (4) + weather (13) = 18 |
| History window | 12 steps (1 h) | 7 days |
| Horizon | 1 step (5 min) | 1 day |
| Split (chronological) | 60 / 20 / 20 | 70 / 15 / 15 |

## Running the main experiments

```bash
# PEMS03, clean rare-event comparison of the FL methods
python run_rare_event_baseline_comparison.py --device cuda:0

# PEMS03, the same comparison under FR / PA attacks (reads the clean results above)
python run_rare_event_attack_baseline_comparison.py --device cuda:0

# PEMS03, SI-ChainFL+TaskGate (trust-soft task gate) verification
python run_trust_soft_task_gate.py --device cuda:0

# PEMS03, robustness matrix: 8 methods + TaskGate under clean / FR / PA attacks, seeds 0-4
python run_current_code_robustness_matrix.py --plan        # list the planned runs
python run_current_code_robustness_matrix.py --device cuda:0

# HSR-105, 8 methods x {FR, PA} x {10, 50, 90}% x seeds 0-4
python scripts/run_hsr105_table2.py --validate             # check the HSR-105 input files
python scripts/run_hsr105_table2.py --execute --resume --device cuda:0
python scripts/run_hsr105_table2.py --summary-only         # tables / figures from raw results
```

Each runner accepts `--help`. Results are written to `results/` and the rare-event label cache to
`rare_event_artifacts/` (both ignored by git).
