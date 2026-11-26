import torch
import torch.nn as nn

from models.network import DINOV3_EMBED_DIM, build_dinov3, build_projection_head


class DeploymentModel(nn.Module):
    """Inference model of COTRATE: frozen DINOv3 + trained projection head + stored anchor features.

    forward(image) returns the traversability score in [0, 1] of every pixel: the mean cosine similarity of
    the pixel's learned feature to the anchor features (reference terrain), mapped from [-1, 1] to [0, 1].
    """

    def __init__(self, backbone, head, anchor_features):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.register_buffer("anchor_norm", anchor_features / anchor_features.norm(dim=1)[:, None])

    @torch.no_grad()
    def forward(self, x):
        feat = self.backbone.get_intermediate_layers(x, n=1, reshape=True)[0]
        feat = nn.functional.interpolate(self.head(feat), size=x.shape[-2:], mode='bilinear')
        feat = feat / feat.norm(dim=1)[:, None]
        score = torch.einsum('bcwh, ac -> bawh', feat, self.anchor_norm).mean(dim=1)
        return (score + 1) / 2

    @classmethod
    def from_weights(cls, weights_path, dinov3_repo, dinov3_weights, device="cuda"):
        """Builds the model from a file created by export_weights.py (head + anchors, ~1 MB)."""
        weights = torch.load(weights_path, map_location="cpu")
        backbone = build_dinov3(dinov3_repo, dinov3_weights)
        head = build_projection_head(DINOV3_EMBED_DIM, weights["d_model"])
        head.load_state_dict(weights["projection_vision"])
        model = cls(backbone, head, weights["anchor_features"]).to(device).eval()
        return model, weights["image_size"]
