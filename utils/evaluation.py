import numpy as np
import torch
from scipy.stats import spearmanr, kendalltau

from utils.coreset import compute_coreset


class TerrainMean:

    def __init__(self, order):
        self.terrain_score = {}
        self.order = order


    def __call__(self, score, terrain, mask):

        valid_score = mask != -1

        for i in range(len(terrain)):
            if terrain[i] in self.order:
                # for all terrains in training
                if torch.isnan(score[i, valid_score[i]]).sum() > 0:
                    print(terrain[i], mask[i])
                if terrain[i] in self.terrain_score:
                    self.terrain_score[terrain[i]].append(score[i, valid_score[i]])
                else:
                    self.terrain_score[terrain[i]] = [score[i, valid_score[i]]]

    def evaluate(self):

        eval, gt, terrain_list = [], [], []
        for terrain, values in self.terrain_score.items():
            print(self.order[terrain])
            stacked_values = torch.cat(values).cpu().numpy()
            eval.append(stacked_values.sum()/stacked_values.shape[0])
            gt.append(self.order[terrain]["mean"])
            terrain_list.append(terrain)
            print(terrain, stacked_values.std(), stacked_values.shape[0])

        eval = np.asarray(eval)
        gt = np.asarray(gt)

        # Zip the strings and values together
        zipped = zip(eval, terrain_list)
        sorted_zipped = sorted(zipped)
        print(sorted_zipped)

        zipped_gt = zip(gt, terrain_list)
        sorted_zipped_gt = sorted(zipped_gt)
        print(sorted_zipped_gt)

        tau, p_value_tau = kendalltau(gt, eval)
        print(f"Kendall's tau to all: {tau}, p-value: {p_value_tau}")

        rho, p_value_s = spearmanr(gt, eval)
        print(f"Spearman's rho to all: {rho}, p-value: {p_value_s}")

        value_range = np.max(eval) - np.min(eval)
        print(f"Range: {value_range}")

        # eval = (eval - eval.mean()) / eval.std()
        # gt = (gt - gt.mean()) / gt.std()
        mae = np.mean(np.abs(gt-eval))

        return tau, p_value_tau, rho, p_value_s, value_range, mae

def compute_final_scores(output, cos_feature_space=False, vanilla_dl_space=False, no_indices=1000, sel_type="random"):
    """Traversability score of every pixel: mean cosine similarity of its feature to the anchor features,
    mapped to [0, 1] (COTRATE), or the sigmoid output of the DeepLab-style baseline."""
    dino_feat = output['dino_feat']
    dino_anchor = output['anchor_feat']

    if cos_feature_space:
        dino_anchor = compute_coreset(features=dino_anchor, coreset_budget=no_indices, coreset_type=sel_type)
        a_norm = dino_anchor / dino_anchor.norm(dim=1)[:, None]
        b_norm = dino_feat / dino_feat.norm(dim=1)[:, None]
        patch_scores = torch.einsum('bcwh, ac -> bawh', b_norm, a_norm).mean(dim=1)
        patch_scores = (patch_scores + 1) / 2
    elif vanilla_dl_space:
        patch_scores = torch.sigmoid(dino_feat)[:, 0]
    else:
        raise ValueError("Either cos_feature_space or vanilla_dl_space has to be set.")

    return patch_scores


def average_scores_by_area(score_mask, area_mask, eval=False):
    """
    Compute a new mask where each area in `area_mask` is filled with the average score
    from `score_mask` for that area, ignoring the label 0 and zero scores.
    
    Args:
        score_mask (torch.Tensor): Tensor of shape (H, W) containing scores.
        area_mask (torch.Tensor): Tensor of shape (H, W) where each unique value represents an area,
                                  excluding the label 0 for processing.

    Returns:
        torch.Tensor: Mask with the averaged scores per area, excluding zero scores.
    """
    output_mask = torch.ones_like(score_mask) * -1 # Initialize output mask with zeros

    unique_areas = torch.unique(area_mask)  # Get unique area labels
    unique_areas = unique_areas[unique_areas != -1]  # Exclude label 0

    if len(unique_areas) == 0:
        print("No terrains in dino mask!")

    for area in unique_areas:
        area_indices = (area_mask == area)  # Boolean mask for the current area
        if area == 0.:
            output_mask[area_indices] = score_mask[area_indices]
        elif area_indices.any():  # Check if there are any pixels for this area
            selected_scores = score_mask[area_indices]
            non_zero_scores = selected_scores[selected_scores != -1] # Exclude -1 
            # Compute mean score only if there are non-zero scores
            if non_zero_scores.numel() > 0: #  and ((non_zero_scores.numel() / selected_scores.numel()) > 0.01):
                 mean_score = non_zero_scores.mean()
            else:
                mean_score = -1
            
            output_mask[area_indices] = mean_score  # Assign mean score to all pixels in the area

    assert (area_mask == -1).sum() <= (output_mask == -1).sum()

    # if more patches were set in original setting, ignore SAM and do without
    if not eval and ((score_mask == -1).sum() < (output_mask == -1).sum()):
        print("Masks too small!", (score_mask == -1).sum(), (output_mask == -1).sum(), len(score_mask.unique()), score_mask.unique()[0], unique_areas)
        output_mask = score_mask
        # area_mask = torch.ones_like(score_mask) * -1
        # area_mask[score_mask != -1] = 0

    return output_mask


def one_hot_encode(mask, n=100, ignore=1):
    # add +1 as some are -1, remove -1
    mask = mask + 1
    one_hot = torch.eye(n + 1).to(mask.device) 
    mask = torch.clamp(mask, min=0, max=n)
    mask_one_hot = one_hot[mask.int()]
    mask_one_hot = mask_one_hot[..., ignore:]
    return mask_one_hot.permute(0, 3, 1, 2)
