import torch
from torch import nn

from utils.coreset import compute_coreset


class RankingFeatureLoss(nn.Module):
    """Alignment loss L_align: the (cosine) similarity of every labelled patch feature to a set of
    anchor features (reference terrain) is regressed onto the traversability score of that patch.

    cos_feature_space: similarity of the learned d-dim features to the anchors (COTRATE).
    vanilla_dl_space:  a single sigmoid output regressed onto the score (DeepLab-style baseline).
    """

    def __init__(self, cos_feature_space=False, vanilla_dl_space=False, no_indices=100, sel_type="cfps"):
        super().__init__()
        self.mse = nn.MSELoss(reduction='none')
        self.cosine = cos_feature_space
        self.vanilla = vanilla_dl_space
        self.no_indices = no_indices
        self.sel_type = sel_type

    def __call__(self, dino_anchor, dino_feat, mask):
        # mask = [segment mask, score mask]; score -1 marks unlabelled pixels
        valid = mask[1][:, None] != -1
        sim_gt_matrix = mask[1][:, None]

        # reduce the anchor features to `no_indices` representatives
        dino_anchor = compute_coreset(features=dino_anchor, coreset_budget=self.no_indices, coreset_type=self.sel_type)
        dino_anchor = dino_anchor[:self.no_indices]

        if self.cosine:
            sim_gt_matrix = 2 * sim_gt_matrix - 1
            a_norm = dino_anchor / (dino_anchor.norm(dim=1)[:, None] + 1e-6)
            b_norm = dino_feat / (dino_feat.norm(dim=1)[:, None] + 1e-6)
            sim_matrix = torch.einsum('bcwh, ac -> bawh', b_norm, a_norm)
            valid = valid.repeat(1, self.no_indices, 1, 1)
            sim_matrix = sim_matrix[valid]
            sim_gt_matrix = sim_gt_matrix.repeat(1, self.no_indices, 1, 1)[valid]
        elif self.vanilla:
            sim_matrix = torch.sigmoid(dino_feat)[valid]
            sim_gt_matrix = sim_gt_matrix[valid]
        else:
            raise ValueError("Either cos_feature_space or vanilla_dl_space has to be set.")

        loss = self.mse(sim_matrix, sim_gt_matrix).mean()

        if torch.isnan(loss):
            print("NaN in ranking loss", (mask[1] != -1).sum())

        return loss
