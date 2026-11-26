"""Exports the weights of a trained COTRATE model for inference.

A training checkpoint also contains the frozen DINOv3 backbone and the optimizer state. This script keeps
only the trained projection head plus the anchor features of the reference terrain (asphalt), computed with
the final model, so that inference needs nothing but an image (see inference.py).

  python export_weights.py --cfg_path cfgs/spot/cotrate.yaml --increment 8 --out weights/cotrate_spot.pth
"""
import argparse

import numpy as np
import torch

from config import load_cfg
from data import RankingDatasetAccumulated
from models import MultimodalContrastiveLearningModule, load_checkpoint

parser = argparse.ArgumentParser(description="Export COTRATE weights for inference")
parser.add_argument("--cfg_path", required=True, type=str, help="Config used for training.")
parser.add_argument("--increment", type=int, default=8, help="Increment whose final checkpoint is exported.")
parser.add_argument("--checkpoint", type=str, default=None,
                    help="Checkpoint to export (default: <output_dir>/<name>/<split><increment>/model_final.pth).")
parser.add_argument("--out", required=True, type=str, help="Output file.")
parser.add_argument("--num_anchors", type=int, default=1000, help="Number of stored anchor features.")


def main(args):
    cfg = load_cfg(args.cfg_path)
    assert cfg.rank.cos_feature_space and not cfg.decoder.fpn and not cfg.ensemble.enabled, \
        "Only the COTRATE feature-space model can be exported."
    cfg.debug = True
    cfg.data.data_split = cfg.data.data_split[:-1] + str(args.increment)
    checkpoint = args.checkpoint or f"{cfg.output_dir}/{cfg.wandb.name}/{cfg.data.data_split}/model_final.pth"

    model = MultimodalContrastiveLearningModule(cfg).to(cfg.device)
    model, _, _, _ = load_checkpoint(checkpoint, model)
    model.eval()

    # anchor features of the final model, anchor images resized without augmentation
    anchor_images, _, anchor_masks = RankingDatasetAccumulated('val', cfg).get_anchor_data()
    with torch.no_grad():
        feat, _ = model(anchor_images.to(cfg.device))
    feat = feat.permute(0, 2, 3, 1)[anchor_masks.to(cfg.device) != -1]
    idx = torch.from_numpy(np.random.RandomState(cfg.seed).permutation(len(feat))[:args.num_anchors]).to(feat.device)
    anchor_features = feat[idx].cpu()

    torch.save({"projection_vision": model.projection_vision.state_dict(),
                "anchor_features": anchor_features,
                "d_model": cfg.decoder.d_model,
                "image_size": cfg.data.image_size,
                "source_checkpoint": checkpoint}, args.out)
    print(f"Saved {args.out} with {len(anchor_features)} anchor features from {checkpoint}")


if __name__ == "__main__":
    main(parser.parse_args())
