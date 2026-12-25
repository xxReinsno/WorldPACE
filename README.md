<div align="center">

# WorldPACE

### Physically Aligned Post-Training for Reliable World Modeling

[![arXiv](https://img.shields.io/badge/arXiv-2612.40834-b31b1b)](https://arxiv.org/abs/2612.40834)
[![Project](https://img.shields.io/badge/Project-WorldPACE-008579)](https://xxreinsno.github.io/worldpace/)
[![Video](https://img.shields.io/badge/Video-02%3A03-354457)](https://xxreinsno.github.io/worldpace/demo.mp4)

Yuquan Xue · Chuanrui Zhang · Zhiliang Zhu · Zhirui Fang · Jinwei Liu · Baorui Ma · Ziwei Wang

[**Installation**](#quick-start) · [**Data preparation**](DATA.md) · [**Training recipes**](configs/paforcing3) · [**Rollout evaluation**](paforcing3/evaluate.py) · [**Citation**](#citation)

</div>

**What happens when a robot closes its gripper beside a bottle?** A video model can show the bottle rising even when the grasp fails. WorldPACE trains action-conditioned world models to predict the outcome of contact and carry that outcome forward across a long rollout.

[![WorldPACE interaction examples, method and results](assets/worldpace.png)](https://xxreinsno.github.io/worldpace/)

## Method

- **Value-guided experience calibration** steers a frozen policy toward actions with different predicted values. Executing the actions provides examples of both successful and failed interactions. [Trajectory format](DATA.md)
- **Physically aligned forcing** trains the world model on its own generated history. Spatial and temporal feature losses anchor predictions to the recorded observations. [Training step](paforcing3/model_mixin.py) · [Losses and history sampling](paforcing3/mechanisms.py)

## Cosmos 3 on WorldArena 2.0

| Overall score ↑ | All trajectories | Out of distribution |
|:---|---:|---:|
| Base | 33.0 | 33.3 |
| **WorldPACE** | **46.4** | **50.1** |

The scores come from [Table 1 of the paper](https://arxiv.org/pdf/2612.40834). The [project page](https://xxreinsno.github.io/worldpace/#results) includes the metric breakdown and real-robot demonstrations.

## Quick start

This repository provides the Cosmos 3-Nano implementation for RoboTwin Track 1. Use Linux, a CUDA 13.0 compatible driver, Git and uv. The training pipeline uses a single node with eight dedicated GPUs. The setup script checks out NVIDIA Cosmos Framework at revision `7cfaf7854b2114eda5deb36250a7e8f00c64d69e` and uses its Python 3.13 training environment.

```bash
git clone https://github.com/xxReinsno/WorldPACE.git
cd WorldPACE
bash scripts/setup.sh
source scripts/env.sh
python -m pytest tests/test_mechanisms.py tests/test_causal_compat.py tests/test_data_pipeline.py -q
```

### Prepare the inputs

Set `WORLDPACE_HOME` to an absolute directory before sourcing the environment if you prefer a different location. The default is `./workspace`. Obtain these assets under their respective terms. Model weights and recorded episodes are external dependencies.

| Path under WORLDPACE_HOME | Asset |
|---|---|
| models/Cosmos3-Nano/ | [Cosmos 3-Nano](https://modelscope.cn/models/nv-community/Cosmos3-Nano) complete release with tokenizer |
| models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth | [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) |
| models/dinov3-vitb16-pretrain-lvd1689m/ | [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) Transformers snapshot |

Prepare a [trajectory index](DATA.md) with official demonstrations and value-guided rollouts. Conversion reads the local release on CPU and verifies a sample of the saved distributed checkpoint tensors.

```bash
python -m paforcing3.convert_release --model Cosmos3-Nano
python scripts/prepare_data.py /path/to/episodes.json
python -m paforcing3.preflight --data --require-native
bash scripts/run.sh bottle_run
```

### What runs

1. Fit the action-conditioned Base on demonstrations for 20,000 steps.
2. Initialize WorldPACE from the Base checkpoint for 20,000 more steps. Each global batch has one demonstration per three guided clips. The model uses temporal causality, self-generated history after warm-up, and spatial and temporal DINO feature alignment.
3. Evaluate both EMA checkpoints on complete official test and guided validation episodes with five observed frames, eight predicted frames per subsequent window and 35 denoising steps. The runner saves paired videos, PSNR, SSIM and RGB error. LPIPS requires cached AlexNet weights. WorldArena's separate benchmark scorer is outside this rollout pipeline.

The default is four clips per GPU. Set `COSMOS3_BATCH_SIZE=1` before preparation on smaller GPUs. Set `WANDB_MODE=online` with your own authenticated account to enable logging. Logging defaults to disabled.

Run the same command with the same run name, code and configuration to resume. Inspect `results/cosmos3-paforcing/bottle_run/status.json` and `evaluation/` under the run directory. Checkpoints live in `checkpoints/cosmos3-paforcing/robotwin_cosmos3_paforcing/track1/` under the workspace.

## Scope and verification

This code consumes precollected VEC trajectories. It includes eight training recipes, model extensions and long-horizon evaluation. Policy training, robot control and collection infrastructure are separate. The CPU tests cover temporal visibility, gradients, action alignment, sampler resume and rollout boundaries. A fresh GPU run of this portable package is pending.

## Citation

```bibtex
@misc{xue2026worldpace,
  title = {{WorldPACE}: Physically Aligned Post-Training for Reliable World Modeling},
  author = {Xue, Yuquan and Zhang, Chuanrui and Zhu, Zhiliang and Fang, Zhirui and
            Liu, Jinwei and Ma, Baorui and Wang, Ziwei},
  year = {2026},
  eprint = {2612.40834},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.40834}
}
```
