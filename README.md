# SI-ChainFL

Core code of **SI-ChainFL** (Shapley-incentivized, blockchain-assisted federated learning) for
rare-event-aware traffic / passenger-flow forecasting on **PEMS03** and **HSR-105** (Chengdu East
high-speed rail).

The repository contains the method implementation, the default hyper-parameters, the PEMS03
dataset and the runners of the main results table (SI-ChainFL and the seven FL baselines on both
datasets). The HSR-105 data are not included (see Data). Experiment outputs and the code of the
other experiments (Shapley-based and blockchain-based baselines, privacy, incentive, scalability and
ablation studies) are not included.

## Repository layout

| File | Content |
|---|---|
| `config.py` | All command-line options and their default values (hyper-parameters) |
| `data.py` | Graph forecasting data: station / sensor clients, ego sub-graph samples, quality and summary vectors |
| `hsr105_data.py` | HSR-105 data loader (chronological split, calendar + weather channels) |
| `incentive_hsr/`, `incentive_hsr_matched/` | HSR-105 world with the same synthetic event processing as PEMS03 |
| `rare_event_data.py` | Rare-event labels (natural robust-z rule or reproducible predictable synthetic events) |
| `models.py` | STGCN forecaster (regression head + rare-event head) |
| `shapley.py`, `predictable_rare_utility.py`, `shapley_regression.py` | Multi-objective Shapley contribution estimation (accuracy / diversity / quality utilities) |
| `chain.py` | Stake-weighted validator voting, threshold commit and block creation |
| `fl.py`, `rare_event_experiment.py`, `rare_event_calibration.py` | Federated training loop, baselines, attacks (FR / PA) and rare-event evaluation |
| `trust_anchored_sichainfl.py`, `trust_weight_audit.py` | Task-gain gate on the aggregation weights (TaskGate) |
| `cross_dataset_diagnosis/`, `cross_dataset_phase2/`, `guard_budget/`, `broadcast_sweep/` | Candidate aggregations and utility-constrained selection of the final SI-ChainFL |
| `fresh_seed_validation/`, `p3c_main_table/`, `configs/` | Frozen configuration of the final SI-ChainFL (`P3C`), its training task and summary |
| `hsr_taskgate_matrix/`, `mean_candidate_baselines/` | Configurations and training tasks of the baselines |
| `fededge_fix/` | FedEdge with free-riding updates aggregated once per round |
| `controlled_contribution.py`, `fair_efficiency/`, `runtime_scalability/`, `taskgate_v2/` | Shared helpers imported by the packages above |
| `run_*.py`, `scripts/run_*.py` | Experiment runners (see below) |
| `experiments.py`, `pa90_metric_provenance.py`, `report_pa90_task_gate_test.py` | Helpers imported by the runners |
| `MANIFEST.txt` | Size and SHA-256 of every file |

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
2023-01-01 to 2024-12-31 (731 days), with calendar metadata, daily weather and a correlation-based
proxy graph. The flow is semi-synthetic: 2023-01-01 to 2023-03-31 is observed (85 days, plus 5
imputed days), and the remaining 641 days are generated from the observed pattern and the calendar.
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

`python run_hsr_taskgate_matrix.py check` loads these files and builds the experiment on the CPU, without training.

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

Rare events are reproducible synthetic bursts injected into the flow of both datasets: about 3% of the
samples, 3 times the robust scale of the node, 6 steps long (6 days for HSR-105).

Main results table: 20 clients, 50% selected per round, 10 rounds, 1 local epoch, batch size 256, SGD
with learning rate 0.01, 10 validators, no differential privacy, seeds 0-4. Scenarios: clean, free-riding
(FR) and poisoning (PA) with 10%, 50% and 90% malicious clients.

## Running the main experiments

```bash
# SI-ChainFL (final version, internal name P3C) on both datasets
python scripts/run_p3c_main_table.py plan                  # list the planned runs
python scripts/run_p3c_main_table.py selftest              # CPU, no data, no training
python scripts/run_p3c_main_table.py main --datasets pems03 --run-id main --device cuda:0
python scripts/run_p3c_main_table.py main --datasets hsr --run-id main_hsr --device cuda:0
python scripts/run_p3c_main_table.py summarize results/p3c_main_table/main

# PEMS03 baselines (FedAvg, FedProx, FedEdge, FedSage, FLTrust, RAGA, P2FMS), in this order:
# each step reads the results of the previous ones; the last one gives the 7-scenario matrix
python run_rare_event_baseline_comparison.py --device cuda:0
python run_rare_event_attack_baseline_comparison.py --device cuda:0
python run_trust_soft_task_gate.py --device cuda:0
python run_pa90_current_code_full_benchmark.py --device cuda:0        # PA 90%, reused by the matrix
python run_current_code_robustness_matrix.py --plan                   # list the remaining runs
python run_current_code_robustness_matrix.py --device cuda:0

# HSR-105 baselines, same methods and scenarios
python run_hsr_taskgate_matrix.py plan
python run_hsr_taskgate_matrix.py check                               # CPU, checks the HSR-105 files
python run_hsr_taskgate_matrix.py formal --device cuda:0

# FedEdge under FR, both datasets (mode `first`: a free-riding update is aggregated once per round)
python scripts/run_fededge_fix.py plan
python scripts/run_fededge_fix.py formal --device cuda:0

# Quick check: 1 calibration + 1 run of 2 rounds
python scripts/run_p3c_main_table.py smoke --scenarios pa_0.90 --device cuda:0
```

The matrix runners also contain earlier versions of SI-ChainFL (without candidate selection). The
SI-ChainFL row of the main results table comes from `scripts/run_p3c_main_table.py`. The FR results of
FedEdge come from `scripts/run_fededge_fix.py`; in the matrix runners the free-riding update is aggregated
twice per round and FedEdge diverges under FR 90%.

Each runner accepts `--help`. Results are written to `results/` and the rare-event label cache to
`rare_event_artifacts*/` (both ignored by git).
