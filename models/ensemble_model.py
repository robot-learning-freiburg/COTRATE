import copy
import torch
import torch.nn as nn

from models.network import build_dinov3, build_projection_head, DINOV3_EMBED_DIM


class EnsembleModel(nn.Module):
    """
    Shared frozen dinov3 backbone with N independent decoder heads.

    Model (head) selection follows the buffer-based continual adaptation strategy:
    the shared backbone embeds an incoming frame buffer, and the head whose running
    embedding centroid has the lowest cosine difference to the buffer is selected for
    further training. If every active head's cosine difference exceeds `cd_new`, a new
    head is activated by copying the weights of the most similar head; once all N slots
    are active, the least-recently-used head is recycled instead.

    Note: the active/centroid/last_used bookkeeping is per-run state and is not part of
    the checkpoint (only head weights are saved/restored), so head "specialization"
    history resets at the start of every increment even though head weights persist.
    """

    # EMA factor for updating a reused head's centroid with the new buffer embedding.
    CENTROID_MOMENTUM = 0.8

    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.decoder.d_model
        self.backbone = build_dinov3(cfg.dinov3_repo, cfg.dinov3_weights)
        self.embed = DINOV3_EMBED_DIM

        self.n_heads = cfg.ensemble.n_heads
        self.cd_new = cfg.ensemble.cd_new
        self.heads = nn.ModuleList([build_projection_head(self.embed, cfg.decoder.d_model, cfg.decoder.fpn) for _ in range(self.n_heads)])

        # selection bookkeeping (not learnable, not part of state_dict)
        self.active_head = 0
        self.active = [False] * self.n_heads
        self.centroids = [None] * self.n_heads
        self.last_used = [0] * self.n_heads
        self.active[0] = True

    def backbone_features(self, img):
        return self.backbone.get_intermediate_layers(img, n=1, reshape=True)[0]

    def embed_batch(self, img):
        """Mean-pooled, L2-normalized backbone embedding of a batch of frames, used for head selection."""
        with torch.no_grad():
            feat = self.backbone_features(img)
            pooled = feat.mean(dim=(0, 2, 3))
            return torch.nn.functional.normalize(pooled, dim=0)

    def forward(self, img, head_idx=None):
        adapter_feat = self.backbone_features(img)
        idx = self.active_head if head_idx is None else head_idx
        proj_feat = self.heads[idx](adapter_feat)
        proj_feat = torch.nn.functional.interpolate(proj_feat, size=img.shape[-2:], mode='bilinear')
        return proj_feat, adapter_feat

    def select_head(self, buffer_embedding, step):
        """
        Selects (and, if needed, creates/recycles) the head to train on the incoming
        buffer. Returns (head_idx, is_new_or_recycled).
        """
        active_idxs = [i for i in range(self.n_heads) if self.active[i]]

        diffs = {i: 1.0 - torch.nn.functional.cosine_similarity(
            buffer_embedding.unsqueeze(0), self.centroids[i].unsqueeze(0)).item()
            for i in active_idxs if self.centroids[i] is not None}

        if not diffs:
            idx = active_idxs[0] if active_idxs else 0
            self._activate(idx, buffer_embedding, step)
            return idx, True

        best_idx = min(diffs, key=diffs.get)
        best_diff = diffs[best_idx]

        if best_diff <= self.cd_new:
            self._reuse(best_idx, buffer_embedding, step)
            return best_idx, False

        if len(active_idxs) < self.n_heads:
            new_idx = next(i for i in range(self.n_heads) if not self.active[i])
        else:
            new_idx = min(active_idxs, key=lambda i: self.last_used[i])

        self.heads[new_idx].load_state_dict(copy.deepcopy(self.heads[best_idx].state_dict()))
        self._activate(new_idx, buffer_embedding, step)
        return new_idx, True

    def _activate(self, idx, buffer_embedding, step):
        self.active[idx] = True
        self.centroids[idx] = buffer_embedding.detach().clone()
        self.last_used[idx] = step
        self.active_head = idx

    def _reuse(self, idx, buffer_embedding, step):
        m = self.CENTROID_MOMENTUM
        self.centroids[idx] = m * self.centroids[idx] + (1 - m) * buffer_embedding.detach()
        self.last_used[idx] = step
        self.active_head = idx
