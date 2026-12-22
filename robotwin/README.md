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

## Tables

```bash
E=ENTITY P=anchorq-robotwin
python scripts/export_wandb_curves.py $E/$P --group anchorq_robotwin6 --state finished \
    --suite robotwin6 --method anchorq --env-steps-per-x 30
python scripts/export_wandb_curves.py $E/$P --group dsrl_bimanual10 --group dsrl_selected10 --state finished \
    --suite robotwin6 --method dsrl --env-steps-per-x 50 --duplicates all
python scripts/export_wandb_curves.py $E/$P --group pi05_zeroshot_bimanual10 --group pi05_zeroshot_easy31 \
    --state finished --suite robotwin6 --method pi05_zeroshot --kind constant --duplicates all

python scripts/paper_tables.py --curves-dir results/my_curves --table robotwin --rule paper
```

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
