# Self-Supervised Online Robot-Agnostic Traversability Estimation for Open-World Environments

This repository contains the PyTorch implementation of COTRATE proposed in our paper
[Self-Supervised Online Robot-Agnostic Traversability Estimation for Open-World Environments](https://arxiv.org/abs/2605.28442).
Project website: [https://cotrate.cs.uni-freiburg.de/](https://cotrate.cs.uni-freiburg.de/)

<p align="center"><img src="assets/model_diagram.jpg" width="900" alt="COTRATE overview"></p>

## System Requirements and Installation
- Linux, Python 3.10, a CUDA GPU (tested with PyTorch 2.4.1+cu121)
- `pip install -r requirements.txt` (pinned to the tested versions; `torch-cluster` has to match your torch/CUDA version, see [pyg wheels](https://data.pyg.org/whl/))
- Clone [DINOv3](https://github.com/facebookresearch/dinov3) to `third_party/dinov3` and save the ViT-B/16 weights
  `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth` in `checkpoints/`.

## Code execution

### Data
Per robot (Spot, Husky) the dataset folder contains `images/`, `motion_data/`, `camera_info_*.yaml` and, for the test
sequences, `sem_label/` with `label_colors.txt`.
1. Create the traversability scores from the proprioceptive data: `score_clustering/run_spot.sh`, `score_clustering/run_husky.sh`
   (set `DATA_DIR`).
2. Create footprint masks, DINOv3 segment masks and the incremental splits: `data_prep.sh` (set `ROBOT` and `ROOT`).

### Training and evaluation
All configs are in [cfgs](./cfgs) (`spot/`, `husky/`): `cotrate` is our method, the others are the baselines
(`no_replay`, `image_replay`, `imost`, `vae`, `ensemble`, `dl_model`) and the joined training (`joined`). Set `data_path`
and `wandb.entity` in the config.

```bash
python main.py --cfg_path cfgs/spot/cotrate.yaml --increment 8           # trains the increments 0 to 8
python main.py --cfg_path cfgs/spot/cotrate.yaml --increment 8 --test    # evaluates the final model
```

### Inference
Export the trained model (about 1 MB) and predict traversability for images:

```bash
python export_weights.py --cfg_path cfgs/spot/cotrate.yaml --increment 8 --out weights/cotrate_spot.pth
python inference.py --weights weights/cotrate_spot.pth --input path/to/images --output_dir predictions
```

`python tests/smoke_test.py --dinov3_repo third_party/dinov3 --dinov3_weights checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`
runs all configs on a small synthetic dataset to check the installation.

## License
This code is released under the [GPLv3](https://www.gnu.org/licenses/gpl-3.0.en.html) for academic usage. For commercial
usage, please contact [Julia Hindel](https://rl.uni-freiburg.de/people/hindel). If you report results based on the dataset
or code, please consider citing the paper.

```
@article{hindel26cotrate,
  title={Self-Supervised Online Robot-Agnostic Traversability Estimation for Open-World Environments},
  author={Hindel, Julia and Bultmann, Simon and Masnavi, Houman and Cattaneo, Daniele and Valada, Abhinav},
  journal={IEEE Robotics and Automation Letters},
  year={2026},
  pages={1-8},
  doi={10.1109/LRA.2026.3753831},
  note={arXiv:2605.28442}
}
```

## Acknowledgement
This work was funded by the German Research Foundation (DFG) Emmy Noether Program grant number 468878300 and SFB 1597 – 499552394.
