# RoboTwin 2.0

AnchorQ, DSRL and pi0.5 zero-shot on six bimanual RoboTwin 2.0 tasks:
`handover_block`, `handover_mic`, `place_cans_plasticbox`, `lift_pot`,
`place_can_basket`, `move_can_pot`. Everything runs in a Docker image.

Needs: Linux x86_64, an NVIDIA driver with CUDA 12.8 and Vulkan, Docker with
BuildKit, the NVIDIA Container Toolkit, and about 40 GB of GPU memory per
training run. Run every command from the repository root.

## Build

```bash
robotwin/runtime/build.sh                  # image anchorq-robotwin:latest
robotwin/runtime/run.sh 0 policy-smoke     # on GPU 0: loads pi0.5 (downloaded the first time)
```

## Reproduce

```bash
python robotwin/scripts/launch.py --method anchorq dsrl pi05_zeroshot
python robotwin/scripts/launch.py --method anchorq --dry-run    # print the commands only
```

Options (`--gpus`, `--tasks`, `--seeds`, `--offline`, ...):
`python robotwin/scripts/launch.py --help`.

Each command schedules one run per selected method, task and seed. The default
uses all six tasks and seeds 0–3. `--list` shows the fixed scene or policy
seeds. Evaluations use 25 held-out episodes. AnchorQ runs 17,000 decisions
of up to 30 environment steps and evaluates every 2,000 decisions (the last
scheduled evaluation is at 16,000). DSRL runs 10,000 decisions of up to 50
steps and evaluates every 2,000 decisions.

Per-run metrics and episode records are written under
`robotwin/artifacts/reproduce/`. Use the recorded decision and step counts
when comparing checkpoints. In zero-shot evaluation, the episode index
identifies the trial on resume. Its seed records the scene actually executed,
including replacements for scenes the simulator could not initialize.

The earlier RoboTwin table script selected DSRL runs by final score across
overlapping sweeps and paired them by rank to calculate its standard error.
The launcher uses the first scheduled run for each task and seed. The paper's
aggregate is reported in [Table 1](https://arxiv.org/html/2610.22852v2#S4.T1).

## Tests

```bash
cd robotwin && PYTHONPATH=..:$PYTHONPATH python -m pytest tests -q
```

## License

The code is MIT ([LICENSE](../LICENSE)). The image is built from third-party
parts under their own licenses; build and use it locally, do not redistribute
it:

- **CuRobo** (NVIDIA), which `build.sh` compiles and every run uses, is licensed
  for **non-commercial use only**.
- RoboTwin 2.0 and its assets, SAPIEN and mplib (MIT); LeRobot (Apache-2.0);
  PyTorch3D (BSD); the base image `huggingface/lerobot-gpu` with NVIDIA's CUDA
  components (NVIDIA's license); the pi0.5 RoboTwin checkpoint
  [`SidneyXie/pi05_robotwin`](https://huggingface.co/SidneyXie/pi05_robotwin)
  (Apache-2.0); DINOv2 (Apache-2.0); the PaliGemma tokenizer (PaliGemma's
  terms).

## Acknowledgements

[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin),
[SAPIEN](https://github.com/haosulab/SAPIEN),
[mplib](https://github.com/haosulab/MPlib),
[LeRobot](https://github.com/huggingface/lerobot),
[CuRobo](https://github.com/NVlabs/curobo),
[PyTorch3D](https://github.com/facebookresearch/pytorch3d) and the authors of
[`SidneyXie/pi05_robotwin`](https://huggingface.co/SidneyXie/pi05_robotwin).
