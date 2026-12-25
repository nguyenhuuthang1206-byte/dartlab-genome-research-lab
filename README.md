# DartLab Genome — 6-Engine Computational Research Laboratory

Reproducible matched-baseline study chaining all six standalone preview engines of [`ivxxbeats/DartLab-Genome`](https://github.com/ivxxbeats/DartLab-Genome/tree/v0.1.0-preview) (`v0.1.0-preview`, commit `31a25e2038fe7c1e89965b9f1e69ca21f9af3a29`) in standard-library Python 3.12 (zero external packages, zero network calls, fixed seed `42`).

**Interactive Research Workbench:** `https://nguyenhuuthang1206-byte.github.io/dartlab-genome-research-lab/`

## Summary of Findings

1. **Matched-Baseline Strategic Routing (`queue_mm1` + `regret_matching`, 300 trials):**
   - **Arm A (Baseline Heuristic, no Genome):** Mean worst-case delay cost `4.7488`, SLA breach rate `96.67%` (290 / 300), latency `0.0057 ms/decision`.
   - **Arm B (Genome-Equipped Pipeline):** Mean worst-case delay cost `0.7508`, SLA breach rate `43.00%` (129 / 300), mean duality gap `0.033655`, latency `19.49 ms/decision`.
   - **Delta:** **`-84.19%` worst-case cost reduction**, **161 SLA breaches prevented**, **100.0% win rate (300 / 300 trials)**.
2. **Heavy-Traffic Amplification (`push_sum` -> `queue_mm1`):**
   - On the 5-node Ramsey $C_5$ witness graph (`ramsey(5)` -> `GraphIR`), gossip consensus residuals amplify by up to **`66.66x`** in M/M/1 waiting time near $\rho = 0.985$, and trigger **2 false stability flips** ($\hat{\lambda}_{\max} \ge \mu$ while true $\lambda < \mu$) at `steps = 2`.
3. **Confounded Causal Evaluation (`causal.estimate`, 1,200 episodes):**
   - True population ATE: `-0.1340`.
   - **Arm A (Naive unadjusted):** `+0.0800` (Simpson's Paradox sign reversal; abs bias `0.2140`).
   - **Arm B (Genome backdoor adjustment on `burst`):** `-0.1887` (`IDENTIFIED_UNDER_ASSUMPTIONS`; abs bias `0.0547`, 3.9x lower). Unadjusted negative control cleanly returns `ABSTAIN` (`open backdoor`).
4. **Integration Blockers & Stdlib Reference Adapters (`adapters.py`):**
   - `GraphIR`: Bridges incompatible graph formats across `ramsey` (`red_edges`), `connectivity` (`nodes` + `edges` + `removed`), and `push_sum` (directed edge pairs).
   - `run_envelope`: Normalizes `ValueError` exceptions (`queue_mm1`, `push_sum`) and `ABSTAIN` dictionaries (`causal`) into one deterministic status envelope.
   - `propagate_mm1_interval`: Propagates upstream `push_sum.max_error` into `[W_q_low, W_q_high]` bounds and flags `stability_ambiguous` near $\rho \to 1$.

## Reproduction

```bash
git clone https://github.com/nguyenhuuthang1206-byte/dartlab-genome-research-lab.git
cd dartlab-genome-research-lab
git clone --depth 1 --branch v0.1.0-preview https://github.com/ivxxbeats/DartLab-Genome.git upstream/DartLab-Genome
python lab_experiment.py --engine-dir upstream/DartLab-Genome/engines/six-engine-preview --out docs/results.json
python -m unittest discover -s tests -v
```
