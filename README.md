# Reset heading and multi-waypoint AUV navigation

**Research question.** How does initial heading diversity affect soft actor–critic (SAC) route completion under different training arrangements, and do the resulting controllers offer useful operating advantages over conventional guidance?

In the simulated nine-waypoint benchmark, increasing the reset heading range for single-goal training raised mean route completion from **14.11% to 97.98%** across the five widths at 1 million decisions. The narrow arm still captured the near-aligned first waypoint in **99.93%** of attempts. Its losses were concentrated later in the route, where the vehicle entered legs with larger, policy-dependent heading errors. Under full-mission training, the two tested widths achieved **94.95% and 94.85%** at 1 million decisions. Fixed line-of-sight (LOS) guidance and endpoint pursuit each completed **1,536 out of 1,536** development routes. On matched completed routes, fixed LOS used less actuator effort and tracked the assigned path more closely than either full-mission SAC arm.

![Nine-waypoint completion at 500,000 and 1,000,000 decisions. Each small dot represents one of 30 training seeds.](figures/heading-width.png)

## Reproduce the paper’s tables and figures

Install **Git** and **Python 3.12**. Internet access is needed to clone the repository and install the Python packages. The analysis then runs locally on a CPU, takes seconds on a typical laptop, and uses about 250 MB for the repository checkout before Git history and Python dependencies. The analysis uses the archived development outcomes, so it requires neither retraining nor a new ocean-data download.

**Windows PowerShell**

```powershell
git clone https://github.com/Ishwaltz/SURAS_2027.git
cd SURAS_2027
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\reproduce.py
```

**macOS or Linux**

```bash
git clone https://github.com/Ishwaltz/SURAS_2027.git
cd SURAS_2027
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/reproduce.py
```

A successful run prints `PASS` after checking file hashes, case identities, counts, metrics and archived interval calculations. It writes four numbered CSV tables, two figures in PNG and PDF, and supporting diagnostics under `reproduced/`. The figures use a bundled Matplotlib font for portability. The replay panels in Figure 2 are the archived illustrations. On the comparison tables, `steps=0` means deterministic guidance, evaluated once on each case and reused at both SAC checkpoints.

| Paper output | Generated file under `reproduced/` |
| --- | --- |
| Table 1 · Heading-width sweep | `tables/table-1-width-completion.csv` |
| Table 2 · Alternative training arrangements | `tables/table-2-training-arrangements.csv` |
| Table 3 · Completion and full-mission operating metrics | `tables/table-3-full-mission-operating-metrics.csv` |
| Table 4 · Completion by HYCOM month | `tables/table-4-completion-by-hycom-month.csv` |
| Figure 1 · Per-seed completion, means and intervals | `figures/figure-1-reset-heading-width.png` |
| Figure 2 · Later-leg capture and archived tracks | `figures/figure-2-capture-and-archived-replays.png` |
| Supporting results · Seed changes, failure types, scenario metrics and numerical audits | `diagnostics/` |

The [published tables](results/tables), [diagnostics](results/diagnostics) and [paper figures](figures) can also be viewed without running Python.

## Replay a trained controller

The [checkpoint archive](checkpoints) includes all **600** SAC policies evaluated for the paper, with both checkpoints for each seed and arm matched to the original evaluation receipts. The optional CPU replay command runs a published controller through the corresponding archived simulator. It compares each observed gate count and termination to the saved outcome. For the full-mission study it also compares path length, effort, cost, time, RMS tracking and waypoint proximity. The CSV records disagreements individually. Floating-point details can vary across CPU and library builds.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-rollouts.txt
.\.venv\Scripts\python.exe scripts\replay_policy.py narrow --seed 71001 --steps 1000000 --case dev-00-00-0-0
```

**Linux**

```bash
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-rollouts.txt
.venv/bin/python scripts/replay_policy.py narrow --seed 71001 --steps 1000000 --case dev-00-00-0-0
```

On an Apple Silicon Mac, install `requirements-rollouts.txt` from PyPI, then use the same replay command. Remove `--case dev-00-00-0-0` to replay the entire 1,536-case panel for the selected checkpoint. Use `--verify-only` to load the simulation inputs and check the controller without running any route. Use `--help` to list the arms and options. Outputs default to `reproduced/rollouts/`. A simulation replay is more expensive than regenerating the paper from archived outcomes.

The original training and evaluation source and frozen protocols are under [study/](study), including the reset logic, planar vehicle model, HYCOM current composition, observations, reward and original SAC configuration. The original launch scripts depend on the study’s host-specific run layout and training approval files. This release supports reanalysis and checkpoint replay on a different PC. Training new models from scratch would require adapting those launchers.

## Evidence and interpretation

- **Shared panel.** The 1,536 development cases comprise 12 sites, 16 date windows across four 2022 months, four route templates and two residual realizations per geometry. The independent training replication is 30 seeds per learned arm. Both checkpoints evaluate the same learners on the same cases.
- **Different training arrangements.** The five-width comparison changes reset heading range in single-goal training. Full-mission training changes the task and evaluates two initial widths. In the registered development routes the first goal is near-aligned and later-leg headings depend on the policy. Conditional capture describes activated legs and their surviving trajectories.
- **Metrics and limits.** Completion includes every attempt. The main operating metrics summarize completed missions. The matched comparisons use cases completed by both controllers. Failure rows remain available. Effort is an actuator-command proxy. The reported full-mission results are descriptive and the width-study intervals were calibrated conditionally on older resampled data.

See the [data dictionary](docs/DATA.md), [third-party notices](docs/THIRD_PARTY.md) and [SHA-256 manifest](provenance/manifest.json). A held-out test split is withheld from the public release to preserve an uncontaminated evaluation set.
