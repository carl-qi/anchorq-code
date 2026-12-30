# AnchorQ: Sample-Efficient Reinforcement Learning for Policy Improvement via Flow-Reversed Action Anchors

[Paper (arXiv:2610.22852)](https://arxiv.org/abs/2610.22852) | [Project page](https://anchorq-rl.com/)

AnchorQ (`frs_candidate_q` in the code) and the DSRL baseline on LIBERO-90.
The RoboTwin 2.0 experiments are in [`robotwin/`](robotwin/README.md).
Run every command from the repository root.

## Install

```bash
git clone --recurse-submodules https://github.com/carl-qi/anchorq-code.git
cd anchorq-code
uv sync                       # CUDA 12. CUDA 13: uv sync --no-group cuda12 --group cuda13
source .venv/bin/activate
```

Without uv (pip >= 25.1, Python 3.11):

```bash
pip install -e third_party/openpi/packages/openpi-client -e third_party/openpi -e . --group cuda12
```

## Setup

In every shell:

```bash
export PYTHONPATH=$PWD/LIBERO${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=$PWD/.libero
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
set -a; source secrets.env; set +a   # W&B credentials, from: cp secrets.env.example secrets.env
```

Once:

```bash
python -c "import builtins; builtins.input = lambda *a, **k: 'n'; import libero.libero"
python -c "from openpi.shared import download; \
download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'); \
download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'})"
# must print your GPU, not llvmpipe:
python -c "from robosuite.renderers.context.egl_context import EGLGLContext as C; from OpenGL import GL; \
c = C(max_width=64, max_height=64, device_id=0); c.make_current(); print(GL.glGetString(GL.GL_RENDERER).decode())"
```

## Reproduce

Each command runs every task of the split with seeds 0-3 on all visible GPUs
(`--gpus`, `--jobs-per-gpu`, `--offline`, `--dry-run`: see `--help`).
The split presets train for 105,000 decisions. The commands below stop at
50,000 decisions, the nominal 500,000-environment-step budget in Table 1.

```bash
# 15-task split: AnchorQ, DSRL
python scripts/reproduce/launch.py --suite libero15 --method anchorq dsrl --max-decisions 50000

# hard-10 split, warm-started from recorded demonstrations (see below)
python scripts/reproduce/launch.py --suite hard10 --method anchorq dsrl \
    --demo-dir outputs/frs_mwe/demos --max-decisions 50000
```

pi0.5 zero-shot, per task (`--task-id`) and seed:

```bash
python scripts/eval_pi0_libero.py --task-id 79 --seed 0 --num-episodes 20 \
    --wandb-group pi05_zeroshot_libero15 --wandb-name pi05_zeroshot_t79_s0
```

One training run:

```bash
python scripts/train.py +experiment=anchorq_libero15 env.task_id=79 training.seed=0 training.num_rollouts=50000
python scripts/train_dsrl.py +experiment=dsrl_libero15 env.task_id=79 training.seed=0 training.num_rollouts=50000
```

Task ids: 15-task `13 31 35 41 43 44 49 52 69 73 74 75 78 79 81`; hard-10
`1 3 18 25 36 37 49 63 69 78`.

### Hard-10 demonstrations

Record one successful episode per task:

```bash
python scripts/frs_libero_mwe.py --task-id 3 --record-demo --demo-dir outputs/frs_mwe/demos
# control panel: http://127.0.0.1:8000 (remote machine: ssh -L 8000:127.0.0.1:8000 <host>)
```

Keys: W/S, A/D, Q/E move along ±x, ±y, ±z; G toggles the gripper; N lets pi0.5
act; R resets the episode.

### LIBERO tables

The launcher prints the export commands for each method. A table cell requires
one run for each task and each of seeds 0–3. Each run is linearly interpolated
between its measured evaluations at the requested budget. The table reports the
mean and sample standard error of the four seed averages. Missing coverage
leaves the cell empty. Zero-shot uses its measured success rate at both budgets.
Both exporters include the source run ID and flag repeated attempts. Re-export
older CSVs that omit run IDs before making a table.

```bash
# from W&B
python scripts/export_wandb_curves.py ENTITY/anchorq --group anchorq_libero15 --suite libero15 --method anchorq
python scripts/export_wandb_curves.py ENTITY/anchorq --group pi05_zeroshot_libero15 --suite libero15 \
    --method pi05_zeroshot --kind constant
# or from the run directories
python scripts/export_local_curves.py outputs/reproduce --group anchorq_libero15 --suite libero15 --method anchorq

python scripts/paper_tables.py --curves-dir results/my_curves
```

## Tests

```bash
uv sync --extra dev
./tests/run_tests.sh unit
```

## Acknowledgements

[openpi](https://github.com/Physical-Intelligence/openpi) (modified copy in
`third_party/openpi`, with DSRL changes from
[nakamotoo/openpi](https://github.com/nakamotoo/openpi) and
[jesbu1/dsrl_openpi](https://github.com/jesbu1/dsrl_openpi)),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (submodule:
[nakamotoo/LIBERO](https://github.com/nakamotoo/LIBERO)), DSRL (Wagenmaker et
al., arXiv:2506.15799), Flow Reversal Steering (Tang et al., arXiv:2606.13675),
DINOv2, [Robometer](https://github.com/robometer/robometer),
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and
[TorchRL](https://github.com/pytorch/rl).

## License

MIT ([LICENSE](LICENSE)), except: `third_party/openpi` is Apache-2.0 (see its
`LICENSE` and [NOTICE](third_party/openpi/NOTICE)); LIBERO is under its own MIT
license; `anchorq/modules/base/distributions.py` (Stable-Baselines3) and
`anchorq/loggers/wandb_logger.py` (TorchRL) keep their MIT notices. Model
weights are subject to their own terms. The RoboTwin image includes CuRobo,
which is licensed for non-commercial use only (see
[robotwin/README.md](robotwin/README.md#license)).

## Citation

```bibtex
@article{qi2026anchorq,
  title   = {Sample-Efficient Reinforcement Learning for Policy Improvement via Flow-Reversed Action Anchors},
  author  = {Qi, Carl and Dong, Weijun and Wang, Xiaojie and Chen, Peiyi and Sajnani, Rahul and Zhang, Mingyuan and Zhang, Amy and Barreiros, Jose and Nambi, Manikantan and Ratliff, Lillian J. and Randle, Dylan},
  journal = {arXiv preprint arXiv:2610.22852},
  year    = {2026}
}
```
