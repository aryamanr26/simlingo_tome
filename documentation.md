# SimLingo workspace documentation (`simlingo_tome`)

This folder is a working copy of **[SimLingo](https://github.com/RenzKa/simlingo)** (CVPR 2025): a vision–language–action model for closed-loop driving in CARLA, with Bench2Drive-style evaluation, optional training, and local tooling added for **standard CARLA maps** and the **Mcity digital twin**.

The upstream project is described in the root [README.md](README.md). This document focuses on **what lives here**, **commands to run things**, and **how evaluation differs** between CARLA’s original towns and Mcity.

---

## What this repository contains

| Area | Purpose |
|------|---------|
| **`team_code/`** | Closed-loop agent entry point (e.g. `agent_simlingo.py`) used by the leaderboard evaluator. |
| **`Bench2Drive/`** | Fork of the Bench2Drive leaderboard + scenario runner used for closed-loop evaluation (`leaderboard_evaluator.py`, scenarios, routes). |
| **`simlingo_training/`**, **`simlingo_base_training/`** | Training and language evaluation (Hydra configs, `train.py`, `eval.py`). |
| **`leaderboard/`**, **`scenario_runner/`** | Standard CARLA leaderboard assets; route XMLs under `leaderboard/data/` (including local splits). |
| **`leaderboard_autopilot/`**, **`scenario_runner_autopilot/`** | Expert / data-collection oriented leaderboard (Carla Garage / DriveLM lineage). |
| **`dataset_generation/`** | Scripts for generating driving data, VQA, commentary, and dreamer labels (only if you rebuild the dataset). |
| **`eval_single_local.py`**, **`eval_multi_local.py`** | **Local** drivers that spawn `Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py` per route XML, with configurable `route_path`, checkpoint, and output dirs. |
| **`scripts/`** | Environment helper, CARLA vs Mcity launchers, route densification for Mcity, spectator helpers. |

**Data and checkpoints are not bundled in git.** The Mcity dataset package, pretrained weights, database snapshots, and evaluation artifacts are available on Hugging Face: [aryamanr26/simlingo-mcity](https://huggingface.co/datasets/aryamanr26/simlingo-mcity).

| Dataset folder | Contents |
|----------------|----------|
| **`data/`** | Main project data directory containing processed inputs, generated artifacts, and dataset files used by the SimLingo/Mcity experiments. |
| **`database/`** | Active database files used by the project for structured metadata, run information, and experiment state. |
| **`database_backup_20260417_144248/`** | Timestamped database backup from April 17, 2026, preserved for recovery and reproducibility. |
| **`eval_results/`** | Evaluation outputs from model runs, including metrics, visualizations, logs, and per-scenario result artifacts. |
| **`pretrained/`** | Pretrained model checkpoints or weights used to initialize models before training, fine-tuning, or evaluation. |

---

## Prerequisites

1. **CARLA 0.9.15** (matching the Python API expected by `team_code/requirements.txt` and the Bench2Drive stack).  
   - The repo includes `setup_carla.sh` to download and unpack the official Linux release and additional maps.
2. **Conda environment `simlingo`** from `environment.yaml`, plus PyTorch and flash-attn as in [README.md](README.md).
3. **GPU** for SimLingo inference during evaluation (eval scripts pass `--gpu-rank` in the multi-GPU path).

---

## One-time setup commands

From the repository root (adjust paths to your machine):

```bash
# CARLA binary + AdditionalMaps (see setup_carla.sh for URLs and steps)
chmod +x setup_carla.sh
./setup_carla.sh

# Python environment
conda env create -f environment.yaml
conda activate simlingo
pip install torch==2.2.0    # match your CUDA
pip install flash-attn==2.7.0.post2
```

Set environment variables so Python can import CARLA and the leaderboard/scenario_runner packages (same idea as upstream; paths must be yours):

```bash
export CARLA_ROOT=/path/to/CARLA_0.9.15
export WORK_DIR=/path/to/simlingo_tome
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla:${WORK_DIR}/Bench2Drive/leaderboard:${WORK_DIR}/Bench2Drive/scenario_runner:${PYTHONPATH}"
export SCENARIO_RUNNER_ROOT="${WORK_DIR}/Bench2Drive/scenario_runner"
```

For ad-hoc scripts in this repo, **`scripts/common_env.sh`** sources conda, sets `CARLA_ROOT` (with a default you should override), and extends `PYTHONPATH` for Bench2Drive + this repo:

```bash
source /path/to/simlingo_tome/scripts/common_env.sh
```

---

## Running the simulator

### Standard CARLA (original maps / Bench2Drive towns)

From the repo root, load the shared environment, then start the server:

- **`scripts/launch_carla.sh`** — minimal: `cd` to `CARLA_ROOT` and run `./CarlaUE4.sh` (default Unreal args).
- **`scripts/launch_carla_headless.sh`** — for **salloc / SSH** with no display: sets `XDG_RUNTIME_DIR`, `-RenderOffScreen -nosound`, default **`-carla-rpc-port=2000`**. Use this for the three-shell smoke test on a compute node.

```bash
source scripts/common_env.sh
bash scripts/launch_carla.sh              # or: bash scripts/launch_carla_headless.sh
```

Or manually, after sourcing `common_env.sh`:

```bash
cd $CARLA_ROOT && ./CarlaUE4.sh
```

Headless smoke test (from Bench2Drive docs; run from `$CARLA_ROOT` after the same `source`):

```bash
./CarlaUE4.sh -RenderOffScreen -nosound -fps=10 -carla-rpc-port=2000
```

See [Bench2Drive/tools/check_carla.md](Bench2Drive/tools/check_carla.md) for a minimal Python client check (`get_available_maps`, `load_world`, etc.).

### Mcity digital twin

Mcity is **not** a stock CARLA map. In this workspace, **`scripts/launch_mcity.sh`** runs the digital-twin loader from a **separate** checkout (path is hardcoded in that script: `mcity-digital-twin/CARLA/scripts/load_mcity_digital_twin.py`). You must have that project installed and update the script paths for your system. After the twin is loaded, CARLA exposes the Mcity map to the same Python API the leaderboard uses.

**Two shells on the same machine:** first start CARLA as above. In a **second** shell (another SSH session to the same host, another `tmux` pane, etc.), use the same bootstrap, then start the Mcity loader (it talks to the running CARLA; keep both processes up while you work):

```bash
source scripts/common_env.sh
bash scripts/launch_mcity.sh
```

### Datagen smoke test (PDM-lite / `data_agent`)

Before large-scale collection, verify that **sensor data is actually written**. Logging from `team_code/data_agent.py` requires **`DATAGEN=1`**, **`SAVE_PATH`**, **`TOWN`**, **`REPETITION`**, and the **`team_code/data_agent.py`** agent (not a policy-only agent). The privileged expert also needs Leaderboard **MAP** track.

The usual way to do this in a terminal-based workflow is **`salloc` + one or more SSH sessions to the same compute node**—**not** `sbatch`. (Open OnDemand / VNC is optional; the steps are the same, only how you open extra shells changes.) The script `scripts/smoke_test_datagen_local.sh` runs **`python`** in the foreground; it does **not** submit batch jobs.

#### `salloc` + SSH: three shells on the same node (recommended)

Use **one** Slurm allocation, then **three interactive shells** on **that compute node** (do **not** start a second `salloc` for CARLA or Mcity).

1. **From the login node, request a GPU and get a shell** (tune partition / GPUs for your site):
   ```bash
   salloc --gres=gpu:2 --time=2:00:00 --partition=YOUR_PARTITION
   ```
   You should end up on a node (e.g. `aryamanr@lh1400`). Note `hostname` and keep `$SLURM_JOB_ID` in mind if your site’s docs require it for multi-session access.

2. **Shell 1 — CARLA** (leave running; it blocks the console). On a headless node use **`launch_carla_headless.sh`**:
   ```bash
   cd /path/to/simlingo_tome
   source scripts/common_env.sh
   bash scripts/launch_carla_headless.sh
   ```
   Wait until the server is listening (default RPC **2000**).

3. **Shell 2 — Mcity** — open **another** terminal on **your laptop or login node** and SSH to the **same** host, e.g.:
   ```bash
   ssh aryamanr@lh1400
   ```
   (Use your real username and the hostname from step 1; some sites use a full FQDN.) Then:
   ```bash
   cd /path/to/simlingo_tome
   source scripts/common_env.sh
   bash scripts/launch_mcity.sh
   ```
   Leave it running. Optionally confirm: `python -c "import carla; c=carla.Client('localhost',2000); print(c.get_world().get_map().name)"` should show the Mcity map.

4. **BEV map `.h5` (Mcity / any custom map, once per map):** `team_code/data_agent.py` opens a precomputed bird’s-eye raster at `team_code/birds_eye_view/maps_2ppm_cv/<MapName>.h5`, where `<MapName>` is the last segment of `world.get_map().name` (for Mcity: `McityMap_Main.h5`). If that file is missing, the agent crashes with `FileNotFoundError`. After Mcity is loaded, generate it while the world is active:
   ```bash
   cd /path/to/simlingo_tome
   source scripts/common_env.sh
   python scripts/generate_bev_h5_current_world.py --port 2000
   ```
   This can take several minutes on large maps. Default `--pixels-per-meter 2.0` matches `pixels_per_meter_collection` in `team_code/config.py`.

5. **Shell 3 — smoke test** — third SSH (or a new pane) to the **same** node, then:
   ```bash
   cd /path/to/simlingo_tome
   source scripts/common_env.sh
   bash scripts/smoke_test_datagen_local.sh
   ```

If you **only** have one SSH connection to the cluster, use **`tmux`** or **`screen`** on the allocated node and split into three panes; or run CARLA and Mcity in the **background** (`&`) with a sleep in between, then run the smoke script in the **foreground** (order and timing are easier to get wrong; three shells is simpler).

This runs **`leaderboard_autopilot/leaderboard/leaderboard_evaluator_local.py`** for a **single** route (`leaderboard/data/mcity_split/mcity_001.xml` by default), one process, no extra CARLA instance. Each run uses a **new** timestamped folder under `database/smoke_datagen_*` so `AutoPilot`’s save directory creation does not collide with a previous attempt.

**Check success:** after the run, you should find at least **`0000.jpg`** under `rgb/` inside the run’s subfolder under `SAVE_PATH` (search with `find database/smoke_datagen_* -name '0000.jpg'`). Optional overrides: `SMOKE_ROUTE`, `SMOKE_SAVE_ROOT`, `SMOKE_CARLA_PORT`, `SMOKE_TOWN`.

---

## Closed-loop evaluation (local scripts)

Evaluation is **leaderboard-driven**: each job runs `leaderboard_evaluator.py` with `--routes=<one XML file>`, your agent (`team_code/agent_simlingo.py`), and a checkpoint path.

### Configure jobs

Edit the `configs` list at the bottom of:

- **`eval_single_local.py`** — runs routes **one after another** (useful for debugging).
- **`eval_multi_local.py`** — runs routes in **parallel** (one worker per GPU by default).

Each config dictionary must match your layout:

| Key | Meaning |
|-----|---------|
| `checkpoint` | Path to SimLingo weights (e.g. `pytorch_model.pt` from a Hugging Face / training export). |
| `route_path` | Directory of per-route XML files (see below). |
| `out_root` | Where `run/`, `res/`, `out/`, `err/`, `viz/` trees are written. |
| `carla_root` | CARLA 0.9.15 install (for `PythonAPI/carla`). |
| `repo_root` | This repository root. |
| `agent_file` | Usually `team_code/agent_simlingo.py`. |

**Important:** The checked-in paths use **`/home/aryamanr/simlingo_tome`** and **`/scratch/mcity_project_root/...`**. Replace them on your machine before running.

### CARLA original maps — Bench2Drive split

Routes live under:

- `leaderboard/data/bench2drive_split/` — one XML per short route (Bench2Drive-style evaluation over CARLA towns).

Example: point `route_path` to `leaderboard/data/bench2drive_split`, set `out_root` under `eval_results/Bench2Drive`, ensure CARLA is running with the **standard** map set used by those routes.

Run:

```bash
conda activate simlingo
# CARLA server must already be running (e.g. launch_carla.sh or launch_carla_headless.sh on a node)
python eval_single_local.py          # sequential
python eval_multi_local.py --num-gpus 4   # parallel; optional --no-checkpoint
```

### Mcity digital twin

Routes for the local Mcity experiments live under:

- `leaderboard/data/mcity_split/` — e.g. `mcity_001.xml` … `mcity_006.xml` (and related track XML if used).

Workflow:

1. Start the **Mcity** world using your digital-twin loader (`scripts/launch_mcity.sh` after fixing paths).
2. Optionally **densify** sparse waypoints so the global route planner behaves well:  
   `python scripts/densify_mcity_routes.py`  
   (requires a live CARLA client at `--host` / `--port`; see the script’s docstring.)
3. Point `eval_multi_local.py` / `eval_single_local.py` `route_path` to `leaderboard/data/mcity_split` and set `out_root` (e.g. `eval_results/MCity`).

The **same evaluator binary** is used as for Bench2Drive; only the **loaded map** and **route XMLs** change.

### Aggregating Bench2Drive metrics

For the **full 220-route** Bench2Drive benchmark, after all `*_res.json` files are in a `res/` folder:

```bash
python Bench2Drive/tools/merge_route_json.py -f /path/to/.../res
```

That script assumes **220** routes when printing the standard driving score / success rate; if you merge **Mcity** results (fewer routes), expect warnings and interpret averages accordingly—or adapt the script for your route count.

---

## Training and language evaluation

Not required for closed-loop driving-only evaluation.

- Training entry: `simlingo_training/train.py` (SLURM example: `train_simlingo_seed1.sh`).
- Language eval: `simlingo_training/eval.py` (`eval_mode`: QA / commentary / dreaming), metrics in `eval_metrics.py`.

See [README.md](README.md) for dataset download and Hydra config paths.

---

## How we tested: Mcity digital twin vs CARLA’s original maps

| Aspect | CARLA original maps (Bench2Drive split) | Mcity digital twin |
|--------|----------------------------------------|--------------------|
| **World** | Stock CARLA towns (Town01–Town13, etc.) shipped with 0.9.15 + additional maps as needed. | Custom Mcity environment loaded by the digital-twin project’s Python loader, not the default `TownXX` menu. |
| **Routes** | `leaderboard/data/bench2drive_split/*.xml` — many short routes aligned with the public benchmark. | `leaderboard/data/mcity_split/mcity_*.xml` — a small set of local routes tailored to the twin. |
| **Simulator launch** | `scripts/launch_carla.sh` (simple) or `scripts/launch_carla_headless.sh` (salloc/SSH), or vanilla `CarlaUE4.sh`. | `scripts/launch_mcity.sh` (paths must point to your `mcity-digital-twin` tree). |
| **Agent & stack** | Same: `team_code/agent_simlingo.py`, same `leaderboard_evaluator.py`, same checkpoint format. | Same pipeline; map geometry and traffic context differ, so **absolute scores are not comparable** to Bench2Drive without careful alignment. |
| **Route tooling** | Routes are typically dense enough for the leaderboard as shipped. | `scripts/densify_mcity_routes.py` was added to interpolate waypoints via CARLA’s `GlobalRoutePlanner` when Mcity XMLs were too sparse. |

**Takeaway:** Evaluation **machinery** is shared; **content** (map asset + route files) switches between “public CARLA/Bench2Drive” and “Mcity twin.” Always match a running CARLA world to the route files you pass in `route_path`.

---

## Further reading

- Project overview, citations, dataset: [README.md](README.md)
- Bench2Drive benchmark details: [Bench2Drive/](Bench2Drive) and upstream [Thinklab-SJTU/Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)
- CARLA sanity checks: [Bench2Drive/tools/check_carla.md](Bench2Drive/tools/check_carla.md)
