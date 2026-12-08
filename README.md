<p align="center">
  <img src="assets/mosaic.png" alt="Mosaic logo" height="128">
</p>

# Mosaic

**An Extensible Framework for Composing Rule-Based and Learned Motion Planners**

Mosaic is an autonomous driving motion planning framework that uses [arbitration graphs](https://github.com/KIT-MRT/arbitration_graphs) to combine heterogeneous trajectory planners into a unified, explainable decision-making structure. It integrates a rule-based planner ([PDM-Closed](https://github.com/autonomousvision/tuplan_garage)) and a learning-based planner ([FlowDrive](https://github.com/einsteinguang/flow_drive_planner)) with centralized trajectory verification and scoring, making every selection decision transparent and traceable.

On the [nuPlan](https://github.com/motional/nuplan-devkit) Val14 benchmark, Mosaic achieves state-of-the-art closed-loop performance without retraining either planner or requiring additional data.

---

> **Note:**  
> Tagged releases match specific revisions of the paper or the PhD thesis.
> Check out the matching tag to reproduce those results.

[![Code v0.3.0](https://img.shields.io/badge/code-v0.3.0-blue?logo=github)](https://github.com/KIT-MRT/mosaic/tree/v0.3.0) [![PhD thesis](https://img.shields.io/badge/PhD_thesis-forthcoming-lightgrey?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI%2BPHBhdGggZmlsbD0id2hpdGUiIGQ9Ik01IDEzLjE4djRMMTIgMjFsNy0zLjgydi00TDEyIDE3bC03LTMuODJ6TTEyIDNMMSA5bDExIDYgOS00LjkxVjE3aDJWOUwxMiAzeiIvPjwvc3ZnPg%3D%3D)](#)

[![Code v0.2.0](https://img.shields.io/badge/code-v0.2.0-blue?logo=github)](https://github.com/KIT-MRT/mosaic/tree/v0.2.0) [![arXiv v3](https://img.shields.io/badge/arXiv-v3-b31b1b?logo=arxiv)](https://arxiv.org/abs/2604.13853v3)

[![Code v0.1.0](https://img.shields.io/badge/code-v0.1.0-blue?logo=github)](https://github.com/KIT-MRT/mosaic/tree/v0.1.0) [![arXiv v1](https://img.shields.io/badge/arXiv-v1-b31b1b?logo=arxiv)](https://arxiv.org/abs/2604.13853v1)

---

<p align="center">
  <a href="https://2026.ieee-iros.org/program/contributed-talks/#b1db4d:467"><img src="assets/venue-badge.svg" alt="IROS 2026 · Contributed Talk"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2604.13853v2"><img src="assets/paper-button.svg" alt="Read the paper"></a>
  &nbsp;&nbsp;
  <a href="https://kit-mrt.github.io/mosaic/"><img src="assets/website-button.svg" alt="Visit the project website"></a>
  &nbsp;&nbsp;
  <a href="https://kit-mrt.github.io/mosaic/slides/index.html"><img src="assets/slides-button.svg" alt="Watch the lightning talk"></a>
</p>

<p align="center">
  <a href="https://kit-mrt.github.io/mosaic/poster_landscape.pdf">
    <img src="iros2026/assets/figures/poster_landscape_preview.png" alt="Mosaic IROS 2026 poster" width="800">
  </a>
</p>

## Results

The results below were produced with v0.3.0 and will appear in the PhD thesis.
They differ slightly from the published paper,
whose numbers are reproduced by [v0.2.0](https://github.com/KIT-MRT/mosaic/tree/v0.2.0).

### nuPlan Val14 and interPlan benchmarks

| Type                | Planner           | Val14 CLS-NR | Val14 CLS-R | interPlan CLS-R |
| ------------------- | ----------------- | :----------: | :---------: | :-------------: |
| Expert              | Log-replay        |      94      |     80      |        -        |
| Learning-based      | FlowDrive         |    91.21     |    85.37    |      36.96      |
|                     | CaRL              |    93.87     |    93.12    |        -        |
|                     | TerraZero         |      -       |    94.19    |    **70.87**    |
| Rule-based & Hybrid | PDM-Closed        |      93      |     92      |       42        |
|                     | FlowDrive*        |    94.81     |    92.96    |      44.05      |
|                     | **Mosaic (ours)** |  **95.35**   |  **94.36**  |      55.50      |

Values of other planners are reproduced as published, including their differing precision.
Mosaic achieves state-of-the-art closed-loop performance on nuPlan Val14
and improves substantially over both component planners on interPlan (+26% CLS-R over FlowDrive\*).

### Ablation study (Val14 CLS-R)

| Configuration           |   CLS-R   | Collisions | Zero-score |  EB rate  |
| ----------------------- | :-------: | :--------: | :--------: | :-------: |
| PDM-Closed (original)   |   92.16   |     25     |     35     |   0.16%   |
| FlowDrive\* (original)  |   92.96   |     25     |     32     |   0.29%   |
| Mosaic w/o verification |   93.26   |     36     |     33     |     -     |
| PDM-Closed only         |   92.34   |     17     |     28     |   0.14%   |
| FlowDrive\* only        |   93.37   |   **15**   |     23     |   0.31%   |
| **Mosaic (full)**       | **94.36** |     16     |   **16**   | **0.10%** |

The original rows run each planner stand-alone with its internal verifier
(speed gate at 5 m/s, 4.05 m/s² emergency brake).
The remaining rows share Mosaic's centralized verifier
(no speed gate, 8 m/s² emergency stop fallback).
*Zero-score* counts scenarios with a zero overall score,
and *EB rate* is the fraction of time steps in which an emergency brake is triggered.
Verification cuts at-fault collisions from 36 to 16 compared with unverified composition,
while composition adds +0.99 CLS-R over the best single planner at the same collision level.

## Architecture

```
Mosaic (PriorityArbitrator)
├── Composer (CostArbitrator)     ← trajectory selector with verification
│   ├── FlowDrive*                ← learning-based planner
│   └── PDM-Closed                ← rule-based planner
└── Emergency Stop   (FALLBACK)   ← hard brake, last resort
```

The **Composer** verifies and scores candidate trajectories from both planners. Unsafe proposals (imminent at-fault collisions) are rejected before scoring. Among verified trajectories, the one with the best score is selected. The scoring function combines multiplicative safety gates (collision, drivable area, driving direction, progress) with a weighted performance score (progress, time-to-collision, comfort).

If neither planner produces a verified trajectory, **Mosaic** falls back to the **Emergency Stop** component.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) package manager (dependencies are synced automatically on first `uv run`)
- [nuPlan dataset](https://www.nuscenes.org/nuplan) (set `NUPLAN_DATA_ROOT` and `NUPLAN_MAPS_ROOT` environment variables)

## Usage

```bash
uv run mosaic simulate          # Run simulation (default: Val14 CLS-R)
uv run mosaic analyze           # Print summary of latest experiment
uv run mosaic results           # Launch nuBoard to view results
uv run mosaic plot              # Generate behavior selection pie chart
uv run mosaic cite              # Print BibTeX citation
```

Use `--help` to see all available options per command.

### Quick test

```bash
uv run mosaic simulate -n 1     # Run a single scenario
```

## Reproducing experiments

Run all benchmarks and ablations with a single script:

```bash
bash scripts/run_experiments.sh
```

This runs 8 experiments sequentially and saves analysis outputs to `results/`. Use `--quick` for a smoke test with one scenario per experiment:

```bash
bash scripts/run_experiments.sh --quick
```

**Hardware configuration:**
`scripts/config.sh` sets two machine-specific parameters, namely
`GPUS_PER_SIM` (Ray resource allocation per simulation, controls GPU concurrency) and `THREADS` (CPU threads per Ray node).
Adjust these based on your hardware before running the experiments.


Individual experiments:

| Experiment                | Command                                                    |
| ------------------------- | ---------------------------------------------------------- |
| Val14 CLS-R               | `uv run mosaic simulate`                                   |
| Val14 CLS-NR              | `uv run mosaic simulate -c closed_loop_nonreactive_agents` |
| interPlan CLS-R           | `uv run mosaic simulate -c interplan`                      |
| Ablation: no verifier     | `uv run mosaic simulate --ablation no_verifier`            |
| Ablation: PDM-Closed only | `uv run mosaic simulate --ablation pdm_closed_only`        |
| Ablation: FlowDrive* only | `uv run mosaic simulate --ablation flow_drive_only`        |
| PDM-Closed (original)     | `uv run mosaic simulate --ablation pdm_closed_only -p verifier.parameters.max_ego_speed=5.0 -p emergency_stop_behavior.parameters.min_long_accel=-4.05` |
| FlowDrive* (original)     | `uv run mosaic simulate --ablation flow_drive_only -p verifier.parameters.max_ego_speed=5.0 -p emergency_stop_behavior.parameters.min_long_accel=-4.05` |

The two original experiments run each planner stand-alone with its native internal verifier and emergency-brake fallback reproduced and without arbitration.
They are measured using the velocity-based agent prediction suggested by the FlowDrive authors and therefore differ marginally from the upstream-published numbers.

### Additional experiments

Two further scripts run a sensitivity study of the cost weights
and the additional experiments of the PhD thesis:

```bash
bash scripts/run_sensitivity_study.sh        # TTC and progress weight sensitivity grid
bash scripts/run_additional_experiments.sh   # interPlan single-planner ablations, PDM-Closed first, ego buffer
```

Both accept `--quick` and save their analysis outputs to `results/sensitivity/` and `results/`, respectively.

## Why the forks?

Three dependencies are pinned to personal forks ([nuplan-devkit](https://github.com/ll-nick/nuplan-devkit), [tuplan-garage](https://github.com/ll-nick/tuplan_garage), [interPlan](https://github.com/ll-nick/interPlan)). The changes fall into three categories:

**Packaging** (all three forks): The upstream repositories rely on conda and manual install steps. The forks replace `setup.py`/`requirements.txt` with `pyproject.toml`, pin dependency versions to resolve conflicts, and ensure non-editable installs work correctly by explicitly including config files (YAML, JSON, etc.) that the upstream packages omit.

**Data paths** (nuplan-devkit, interPlan): Minor path configuration fixes required to locate dataset files correctly in a standard environment.

**PDM-Closed prediction** (tuplan-garage): Switches from heading-based to velocity-based agent trajectory prediction, following a recommendation from the FlowDrive authors. This is the setup under which FlowDrive was trained and evaluated. Also adds an option to disable PDM-Closed's internal emergency brake fallback, allowing the arbitration graph to handle that decision instead.

## Development

```bash
uv run pytest                    # Run tests
uv run ruff check .              # Lint
uv run ruff format --check .     # Check formatting
uv run ruff format .             # Auto-format
```

## Citation

Please consider citing our paper if our work is helpful to your research.
A citation for the PhD thesis will be added once it is published.

```bibtex
@inproceedings{lelarge2026mosaic,
  title={Mosaic: An Extensible Framework for Composing Rule-Based and Learned Motion Planners},
  author={Le Large, Nick and Steiner, Marlon and Wang, Lingguang and Poh, Willi and Pauls, Jan-Hendrik and Ta\c{s}, {\"{O}}mer {\c{S}}ahin and Stiller, Christoph},
  booktitle={Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages={5991--5998},
  year={2026},
  address={Pittsburgh, PA, USA},
  doi={10.1109/IROS61738.2026.11776088},
}
```

<details>
<summary>arXiv preprint</summary>

```bibtex
@misc{lelarge2026mosaic,
  title={Mosaic: An Extensible Framework for Composing Rule-Based and Learned Motion Planners},
  author={Le Large, Nick and Steiner, Marlon and Wang, Lingguang and Poh, Willi and Pauls, Jan-Hendrik and Ta\c{s}, {\"{O}}mer {\c{S}}ahin and Stiller, Christoph},
  year={2026},
  eprint={2604.13853},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2604.13853},
}
```

</details>
