"""Traversability prediction for single images or a folder of images.

  python inference.py --weights weights/cotrate_spot.pth --input path/to/images --output_dir predictions

Writes, per image, an overlay (<name>_overlay.png) and the raw score map as 8-bit png (<name>_score.png,
0 = not traversable, 255 = reference terrain). The weights are created with export_weights.py (or downloaded,
see README); DINOv3 code and weights have to be available as for training.
"""
import argparse
import os

import torch
from PIL import Image
from torchvision.transforms import v2

from models.deployment_model import DeploymentModel
from utils.denorm import Denormalize
from utils.vis_utils import overlay_patch_scores

parser = argparse.ArgumentParser(description="COTRATE inference")
parser.add_argument("--weights", required=True, type=str, help="File created by export_weights.py.")
parser.add_argument("--input", required=True, type=str, help="Image or folder with images (png/jpg).")
parser.add_argument("--output_dir", type=str, default="predictions")
parser.add_argument("--dinov3_repo", type=str, default="third_party/dinov3")
parser.add_argument("--dinov3_weights", type=str, default="checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
parser.add_argument("--device", type=str, default="cuda")


def main(args):
    model, image_size = DeploymentModel.from_weights(args.weights, args.dinov3_repo, args.dinov3_weights, args.device)
    transform = v2.Compose([v2.ToImage(), v2.Resize((image_size, image_size)), v2.ToDtype(torch.float32, scale=True),
                            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    denorm = Denormalize()

    if os.path.isdir(args.input):
        paths = sorted(os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    else:
        paths = [args.input]
    os.makedirs(args.output_dir, exist_ok=True)

    for path in paths:
        image = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(args.device)
        score = model(image)[0].cpu()
        name = os.path.splitext(os.path.basename(path))[0]
        Image.fromarray((score * 255).clamp(0, 255).byte().numpy()).save(f"{args.output_dir}/{name}_score.png")
        overlay_patch_scores(denorm(image[0].cpu()).permute(1, 2, 0).numpy(), score).save(f"{args.output_dir}/{name}_overlay.png")
        print(f"{path}: mean score {score.mean():.3f}")


if __name__ == "__main__":
    main(parser.parse_args())
