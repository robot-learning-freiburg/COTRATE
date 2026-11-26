import json
import os
import random

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from utils.evaluation import average_scores_by_area, one_hot_encode

IMAGENET_NORM = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class RankingDatasetAccumulated(Dataset):
    """Images with their DINOv3 segment mask and projected traversability scores (footprint mask).

    Reads the split files created by utils/data/split_data_incremental.py. Every item is
    (filename, [image, terrain, (segment_mask, score_mask)]); unlabelled pixels carry -1.
    The split file also lists the anchor images (reference terrain), exposed via get_anchor_data().
    split: 'train' | 'val' | 'test' | 'replay' (images of previous increments for image replay)
    """

    def __init__(self, split, cfg, prioritized_terrain='anchor', invalid=255, limit_terrain_images=None, novel_terrain_train=False):
        self.invalid = invalid
        self.scores_folder = cfg.masks.scores
        self.segments_folder = cfg.masks.segments
        self.load = split != 'test'
        self.cut_mix = (cfg.cut_mix == 'input' and split == "train")
        if limit_terrain_images is None:
            limit_terrain_images = int(cfg.data.limit_terrain_images)

        size = (cfg.data.image_size, cfg.data.image_size)
        if split == 'train' or split == "replay":
            self.transform = v2.Compose(
                [v2.ToImage(),
                 v2.RandomResizedCrop(size=size, scale=(0.8, 1.2), antialias=True),
                 v2.RandomHorizontalFlip(p=0.5),
                 v2.ColorJitter(brightness=(0.5, 1.2), contrast=0.5, saturation=0.5, hue=0.2),
                 v2.GaussianBlur(kernel_size=3),
                 v2.RandomGrayscale(),
                 v2.ToDtype(torch.float32, scale=True),
                 IMAGENET_NORM])
        else:
            self.transform = v2.Compose(
                [v2.ToImage(),
                 v2.Resize(size),
                 v2.ToDtype(torch.float32, scale=True),
                 IMAGENET_NORM])

        self.data_path = cfg.data.data_path
        split_file = os.path.join(cfg.data.data_path, "ImageSets", cfg.data.data_split, f"{split}.json")

        # Load image paths from the split file
        with open(split_file, 'r') as f:
            image_data = json.load(f)  # {"terrain_type": [list of image paths]}

        if split == "replay":
            self.novel_terrain_train = novel_terrain_train
            self.limit_terrain_images = max((limit_terrain_images // (len(image_data.keys())-2)), 1)

        self.data = []  # List to store tuples of (image_path, terrain_type)
        self.all_data = []

        # Collect all image paths with terrain type information
        for terrain, paths in image_data.items():
            if terrain == "anchor":
                continue
            if split == "replay":
                random.shuffle(paths)
            self.novel_terrain = terrain
            for index, path in enumerate(paths):
                if split == "replay":
                    self.all_data.append((path, terrain))
                if index < limit_terrain_images or (split != 'train' and split != 'replay'):
                    # add path to dataset
                    if not cfg.save_pred and split == 'test':
                        if not os.path.exists(self._paths(path)["label"]):
                            continue
                    elif (split == 'replay') and (terrain == novel_terrain_train):
                        continue

                    self.data.append((path, terrain))

        if split == "replay":
            old_data = [data for data in self.all_data if terrain != novel_terrain_train]
            if limit_terrain_images < len(old_data):
                self.data = random.sample(old_data, limit_terrain_images)
                print(f"Randomly sampled replay {len(self.data)}")
            else:
                self.data = old_data
                print(f"All replay {len(self.data)}")

        print(f"Length of {split} dataset", len(self.data), len(self.all_data))

        self.split = split

        anchor_images, anchor_scores, anchor_masks = [], [], []
        for anchor_rel_path in image_data[prioritized_terrain]:
            paths = self._paths(anchor_rel_path)
            anchor_image = Image.open(paths["image"])
            if not os.path.exists(paths["footprint"]):
                raise FileNotFoundError(f"Anchors need footprint masks! {paths['footprint']}")
            if not os.path.exists(paths["segment"]):
                raise FileNotFoundError(f"Anchors need visual masks! {paths['segment']}")

            footprint = torch.load(paths["footprint"], weights_only=True).float()[1]
            footprint = self.process_scores(footprint)
            if footprint.shape[1] != anchor_image.size[0] or footprint.shape[0] != anchor_image.size[1]:
                footprint = torch.nn.functional.interpolate(footprint.unsqueeze(0).float(), size=(anchor_image.size[1], anchor_image.size[0]), mode='nearest')[0]

            visual_mask = Image.open(paths["segment"])
            visual_mask = torch.from_numpy(np.array(visual_mask)).float()
            visual_mask = self.process_anchor(visual_mask)

            footprint = average_scores_by_area(footprint, visual_mask)

            mask = torch.stack([visual_mask, footprint])
            anchor_image_t, anchor_mask = self.transform(anchor_image, {"mask": torchvision.tv_tensors.Mask(mask)})
            anchor_images.append(anchor_image_t)
            anchor_masks.append(anchor_mask['mask'][0])
            anchor_scores.append(anchor_mask['mask'][1])

        self.anchor_image = torch.stack(anchor_images)
        self.anchor_masks = torch.stack(anchor_masks)
        self.anchor_scores = torch.stack(anchor_scores)

        self.classes = list(set(image_data.keys()) - {'anchor'})

    def _paths(self, rel_path):
        """image, footprint (score) mask, segment mask and ground-truth label file of an image, given its
        path relative to images/ (stored with .pt or .png extension in the split files)."""
        stem = os.path.splitext(rel_path)[0]
        return {"image": os.path.join(self.data_path, "images", stem + ".png"),
                "footprint": os.path.join(self.data_path, f"masks_{self.scores_folder}", stem + ".pt"),
                "segment": os.path.join(self.data_path, f"masks_{self.segments_folder}", stem + ".png"),
                "label": os.path.join(self.data_path, "sem_label", stem + "_gtFine_labelIds.png")}

    def __len__(self):
        """Returns the total number of images in the dataset."""
        return len(self.data)

    def __getitem__(self, idx, ignore_cut_mix=False):
        img_path, terrain_type = self.data[idx]
        folder = os.path.basename(os.path.dirname(os.path.dirname(img_path)))
        file_stem = os.path.splitext(os.path.basename(img_path))[0]
        filename = f"{folder}/{file_stem}.png"

        paths = self._paths(img_path)
        image = Image.open(paths["image"])
        full_path_footprint, full_path_masks, full_path_labels = paths["footprint"], paths["segment"], paths["label"]

        # A truncated/corrupted file (e.g. an interrupted write) should not kill the whole DataLoader
        # worker: log it and treat the sample like one without that mask.
        footprint = None
        if os.path.exists(full_path_footprint) and self.load:
            try:
                footprint = torch.load(full_path_footprint, weights_only=True).float()[1]
                footprint = self.process_scores(footprint)
                if footprint.shape[1] != image.size[0] or footprint.shape[0] != image.size[1]:
                    footprint = torch.nn.functional.interpolate(footprint.unsqueeze(0).float(), size=(image.size[1], image.size[0]), mode='nearest')[0]
            except Exception as e:
                print(f"Corrupted/unreadable footprint file, skipping: {full_path_footprint} ({e})")
                footprint = None

        if footprint is None and self.split == "train":
            print(f"Path {full_path_footprint}' doesn't have footprint.")

        visual_mask = None
        if os.path.exists(full_path_masks) and self.load:
            try:
                visual_mask = Image.open(full_path_masks)
                visual_mask = torch.from_numpy(np.array(visual_mask)).float()
                visual_mask[visual_mask == 0] = -1
            except Exception as e:
                print(f"Corrupted/unreadable mask file, skipping: {full_path_masks} ({e})")
                visual_mask = None
        if visual_mask is None and (self.split == "train" or self.split == "val"):
            print(f"Path {full_path_masks}' doesn't have mask.")

        # ground-truth terrain labels, only used for evaluation
        labels = None
        if os.path.exists(full_path_labels):
            try:
                labels = Image.open(full_path_labels)
                labels = torch.from_numpy(np.array(labels)).int()
            except Exception as e:
                print(f"Corrupted/unreadable label file, skipping: {full_path_labels} ({e})")
                labels = None

        # average the scores inside each segment
        if footprint is not None and visual_mask is not None:
            footprint = average_scores_by_area(footprint, visual_mask)

        if visual_mask is not None and footprint is not None:
            mask = torch.stack([visual_mask, footprint])
        elif visual_mask is not None and labels is not None:
            mask = torch.stack([visual_mask, labels])
        elif labels is not None:
            visual_mask = torch.zeros_like(labels)
            mask = torch.stack([visual_mask, labels])
        else:
            mask = None

        if mask is not None:
            target = {"mask": torchvision.tv_tensors.Mask(mask)}
            img_t, mask = self.transform(image, target)
            sam_mask = mask['mask'][0]
            score_mask = mask['mask'][1]
        else:
            img_t = self.transform(image)
            sam_mask = torch.zeros_like(img_t)[0]
            score_mask = torch.ones_like(img_t)[0] * -1
            if self.split == "test":
                score_mask = score_mask.int()
                sam_mask = sam_mask.int()

        if self.cut_mix and not ignore_cut_mix:
            img_t, sam_mask, score_mask = self.apply_cut_mix(img_t, sam_mask, score_mask)

        return filename, [img_t, terrain_type, (sam_mask, score_mask)]

    def set_replay_ids(self, filenames, random_method=False, novel_replay_terrain=None):
        # Keep specific filenames in the replay buffer
        if len(filenames) == 0 and not random_method:
            self.data = []
            print("Replay buffer is set up without samples!")
        elif len(filenames) == 0 and random_method:
            print("Replay buffer not changed as random_init!")
        else:
            if random_method:
                print(novel_replay_terrain)
                new_data = [self.all_data[i] for i, (_, terrain) in enumerate(self.all_data) if terrain == novel_replay_terrain]
                existing_data = [self.all_data[i] for i, (path, _) in enumerate(self.all_data) if path in filenames]
                sampled = random.sample(existing_data, len(filenames)-1)
                new_data_sampled = random.sample(new_data, 1)

                self.data = sampled + new_data_sampled
                print(f"Updated replay buffer with {len(self.data)} samples with existing.")
            else:
                self.data = [self.all_data[i] for i, (path, _) in enumerate(self.all_data) if path in filenames]
                print(f"Updated replay buffer with {len(self.data)} samples., {len(filenames)}")

    def get_replay_ids(self):
        paths = [self.data[i][0] for i in range(len(self.data))]
        return paths

    def apply_cut_mix(self, img_t, sam_mask, score_mask, min_scale=0.3, max_scale=0.9):

        index = np.random.randint(0, len(self.data))
        (_, (img2, _, (sam_mask2, score_mask2))) = self.__getitem__(index, ignore_cut_mix=True)

        nonzero_indices = torch.nonzero(score_mask2 > 0, as_tuple=False)

        if nonzero_indices.numel() == 0:
            return img_t, sam_mask, score_mask

        # Get bounding box of non-zero region
        y_min, x_min = nonzero_indices.min(dim=0).values
        y_max, x_max = nonzero_indices.max(dim=0).values + 1  # +1 for inclusive slicing

        region_h = y_max - y_min
        region_w = x_max - x_min

        # 2. Random smaller crop within this region
        crop_scale = random.uniform(min_scale, max_scale)
        crop_h = max(1, int(region_h * crop_scale))
        crop_w = max(1, int(region_w * crop_scale))

        y1 = random.randint(y_min, y_max - crop_h)
        x1 = random.randint(x_min, x_max - crop_w)

        # Crop region
        crop_img = img2[:, y1:y1+crop_h, x1:x1+crop_w]
        crop_sam = sam_mask2[y1:y1+crop_h, x1:x1+crop_w] + 500 # add different id!
        crop_score = score_mask2[y1:y1+crop_h, x1:x1+crop_w]

        crop_h, crop_w = crop_sam.shape
        H, W = sam_mask2.shape

        if crop_h > H or crop_w > W:
            raise ValueError("Crop size is larger than input2 size.")

        # Random location for pasting (can be adjusted)
        nonzero_indices_paste = torch.nonzero(sam_mask == -1, as_tuple=False)
        
        if nonzero_indices_paste.numel() == 0:
            print("cutmix failed at pasting!")
            return img_t, sam_mask, score_mask

        top, left = nonzero_indices_paste.min(dim=0).values


        if ((H - crop_h) > top) and ((W - crop_w) > left):
            top = random.randint(top, H - crop_h)
            left = random.randint(left, W - crop_w)
        elif ((W - crop_w) > left):
            crop_h = H - top
            left = random.randint(left, W - crop_w)
            crop_img = crop_img[:, :crop_h]
            crop_sam = crop_sam[:crop_h]
            crop_score = crop_score[:crop_h]
        elif ((H - crop_h) > top):
            crop_w = W - left
            top = random.randint(top, H - crop_h)
            crop_img = crop_img[:, :, :crop_w]
            crop_sam = crop_sam[:, :crop_w]
            crop_score = crop_score[:, :crop_w]
        else:
            crop_h = min(H - top, crop_h)
            crop_w = min(W - left, crop_w)
            crop_img = crop_img[:, :crop_h, :crop_w]
            crop_sam = crop_sam[:crop_h, :crop_w]
            crop_score = crop_score[:crop_h, :crop_w]

        # Paste into input2
        img_t[:, top:top+crop_h, left:left+crop_w] = crop_img
        sam_mask[top:top+crop_h, left:left+crop_w] = crop_sam
        score_mask[top:top+crop_h, left:left+crop_w] = crop_score

        return img_t, sam_mask, score_mask
    
    def process_scores(self, mask):
        """Clamps the scores to [0, 1]; invalid pixels become -1."""
        mask = torch.nan_to_num(mask, nan=self.invalid)
        invalid = mask == self.invalid
        mask = torch.clamp(mask, min=0.0, max=1.0)
        if torch.any(mask[~invalid] < 0) or torch.any(mask[~invalid] > 1):
            print("Scores are ill-defined! Check rescaling!", mask[~invalid].unique())
        mask[invalid] = -1
        return mask

    def process_anchor(self, mask):
        """Keeps only the largest segment of the anchor image (the reference terrain)."""
        one_hot_mask = one_hot_encode(mask.unsqueeze(0), n=200, ignore=2)
        largest_area = one_hot_mask.sum(dim=(2, 3))
        max_class = largest_area.argmax(dim=1) + 1
        mask[mask != max_class] = -1
        return mask

    def get_anchor_data(self):
        return [self.anchor_image, self.anchor_scores, self.anchor_masks]
