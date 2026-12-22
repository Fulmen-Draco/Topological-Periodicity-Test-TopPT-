# Topological Periodicity Test (TopPT) — Table 1 Reproduction, Interactive Explainer & Study Guide

Independent Table 1 reproduction, sensitivity ablations, interactive visual explainer, and study guide for **[Topological Periodicity Test (TopPT) via Confidence Bound of Time-Delay Embeddings](https://arxiv.org/abs/2512.06324v4)** (NeurIPS 2026).

- **Live Reproducibility Space:** https://huggingface.co/spaces/Fulmen-Draco/toppt-2512-06324-table1-repro
- **Live Interactive Explainer (*When Is a Wiggle a Loop?*):** https://huggingface.co/spaces/Fulmen-Draco/toppt-2512-06324-explainer
- **Agent Session Trace Dataset:** https://huggingface.co/datasets/Fulmen-Draco/toppt-2512-06324-agent-trace

## Verdict

**Inconclusive** (verified under recovered diameter-indexed Vietoris–Rips; falsified under the paper's written radius-indexed VR definition at Table 1's sample size without official author code). See [`VERDICT.md`](./VERDICT.md) and [`RESULTS.md`](./RESULTS.md) for the full 4,200-replicate paired breakdown.

## Repository Map

| Path | Description |
| :--- | :--- |
| `reproduce.py` | Single self-contained script running the entire reproduction start-to-finish (VR stability proof, full 4,200-replicate Table 1 run, `endpoint=True` grid ablation, Appendix Table 3 calibration, and paired McNemar stats). Supports `--quick`. |
| `toppt_repro/` | Modular source package (`signals.py`, `toppt.py`, `baselines.py`, `run_synthetic.py`, `analyze.py`, `verify_theory.py`). |
| `requirements.txt`, `Dockerfile`, `environment.txt` | Exact pinned Python dependencies, container definition, and hardware/OS environment details. |
| `RESULTS.md`, `results.json`, `results/` | Paper vs. reproduced Table 1 tables (Diameter VR and Radius VR), per-noise-setting counts & Wilson CIs, paired McNemar stats, and all raw replicate CSVs + JSON configs. |
| `VERDICT.md` | Concise verdict and evidence summary. |
| `logs/`, `logs/INDEX.md` | Full unedited stdout/stderr output of all 12 runs, including the terminated early diagnostic run (`02_diag_25seed_ep_true_ABORTED_exit143_ca48e6ee.log`). |
| `index.html` | Static HTML report page served on the reproducibility Space. |
| `explainer/` | Interactive single-page visual explainer (*When Is a Wiggle a Loop?*, `explainer/index.html` + `explainer/README.md`). |
| `toppt_study_guide.md` | Self-contained study guide covering mathematical preliminaries, paper theorems, why Table 1 is inconclusive, and all six experimental caveats. |
| `agent_trace.jsonl` | Privacy-scrubbed raw JSONL export of the full agent session. |

## Quick Re-Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Fast end-to-end verification (~60 s on 2 CPU cores)
.venv/bin/python reproduce.py --quick --out-dir ./repro_quick --workers 2

# Full paper-scale reproduction (4,200 Table 1 replicates + ablations, ~35 min on 2 CPU cores)
.venv/bin/python reproduce.py --out-dir ./repro_full --workers 2
```
