"""Creates the DINOv3 segment masks of the training images.

For every image the patches that the robot walked over (pixels with a footprint score) are used as seeds:
all patches whose DINOv3 feature has a cosine similarity > 0.85 to a seed patch get the id of that seed
(highest similarity wins), everything else is 0 (no segment). The masks are stored as uint8 png in
<root_path>/<visual_masks_folder>, mirroring the image folder structure.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH_SIZE = 16
SIMILARITY_THRESHOLD = 0.85


class MaskGeneration:
    def __init__(self, dinov3_repo, dinov3_weights):
        self.dinov3_model = torch.hub.load(repo_or_dir=dinov3_repo, model="dinov3_vitb16", source="local",
                                           weights=dinov3_weights, pretrained=True)
        self.dinov3_model.cuda().eval()

    @torch.no_grad()
    def __call__(self, image, scaled_points):
        """image: HxWx3 uint8, scaled_points: Nx2 (x, y) seed pixels. Returns a 1xHxW tensor of segment ids."""
        size = image.shape[:2]
        image_resized = resize_transform(Image.fromarray(image))
        image_resized = TF.normalize(image_resized, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        img = image_resized.unsqueeze(0).cuda()
        feats = self.dinov3_model.get_intermediate_layers(img, n=1, reshape=True)[0]  # [1, D, h, w], h=H//16, w=W//16
        _, D, h, w = feats.shape

        # cosine similarity between all pairs of patches
        feats = feats.squeeze(0).movedim(-3, -1).flatten(0, 1)  # [hw, D]
        feats = F.normalize(feats, p=2, dim=-1)
        cos = feats @ feats.transpose(0, 1)
        cos = cos.unflatten(1, (h, w)).unflatten(0, (h, w))  # [h, w, h, w]
        cos = (cos + 1) / 2  # range [0, 1]

        # similarity map of every seed patch, upsampled to image resolution
        uv = np.floor(scaled_points * np.array([1 / PATCH_SIZE, 1 / PATCH_SIZE])).astype(int)
        u = np.minimum(uv[:, 0], cos.shape[1] - 1)
        v = np.minimum(uv[:, 1], cos.shape[0] - 1)
        sim = cos[v, u].detach().cpu()
        sim = F.interpolate(sim.unsqueeze(1), size=size, mode='bilinear', align_corners=False)[:, 0]

        # every pixel gets the id of its most similar seed, if the similarity is high enough
        argmax_values, argmax_idx = torch.max(sim, dim=0)
        mask = argmax_idx + 1
        mask[argmax_values < SIMILARITY_THRESHOLD] = 0
        return mask.unsqueeze(0)


def resize_transform(image: Image, patch_size: int = PATCH_SIZE) -> torch.Tensor:
    """Resizes the image so that both sides are a multiple of the patch size (height kept)."""
    w, h = image.size
    h_patches = int(h / patch_size)
    w_patches = int((w * h) / (h * patch_size))
    return TF.to_tensor(TF.resize(image, (h_patches * patch_size, w_patches * patch_size)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create DINOv3 segment masks')
    parser.add_argument('--root_path', type=str, help='The dir path of the data.')
    parser.add_argument('--visual_masks_folder', type=str, help='Output folder name, e.g. masks_dinov3_segments.')
    parser.add_argument('--footprint_masks_folder', type=str, help='Footprint folder name, e.g. masks_footprint_scores.')
    parser.add_argument('--dinov3_repo', type=str, default='third_party/dinov3')
    parser.add_argument('--dinov3_weights', type=str, default='checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
    args = parser.parse_args()

    mask_generator = MaskGeneration(args.dinov3_repo, args.dinov3_weights)

    root = f"{args.root_path}/images"
    files = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        for fname in filenames:
            if fname.lower().endswith(".png"):
                files.append(Path(dirpath) / fname)

    for idx, img_path in enumerate(files):
        footprint_path = str(img_path).replace("images", args.footprint_masks_folder).replace("png", "pt")
        full_path_masks = Path(str(img_path).replace("images", args.visual_masks_folder))
        if not os.path.isfile(footprint_path) or os.path.exists(full_path_masks):
            continue
        image = Image.open(img_path)

        # seed pixels: where the robot itself walked (channel 1 of the footprint file)
        global_points = torch.nonzero(~torch.isnan(torch.load(footprint_path)[1]))
        if len(global_points) == 0:
            print("removing", footprint_path)  # no robot position visible in this image
            os.remove(footprint_path)
            continue

        scaled_points = np.array([[int(point[1]), int(point[0])] for point in global_points])
        mask = mask_generator(np.array(image, dtype=np.uint8), scaled_points)

        os.makedirs(os.path.dirname(full_path_masks), exist_ok=True)
        Image.fromarray(mask.numpy().astype(np.uint8)[0]).save(full_path_masks)

        if idx % 10 == 0:
            print(f"Computed {idx}/{len(files)}: {full_path_masks}")
