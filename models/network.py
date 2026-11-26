import torch
import torch.nn as nn

from models.FPN import FPN

DINOV3_EMBED_DIM = 768  # ViT-B/16


def build_dinov3(repo, weights):
    """Frozen DINOv3 ViT-B/16 loaded from a local clone of facebookresearch/dinov3.
    torch.hub returns the model in train mode, where DINOv3 randomly rescales the RoPE coordinates; this is
    left unchanged so training (model.train()) is identical to the experiments, evaluation uses eval mode."""
    backbone = torch.hub.load(repo_or_dir=repo, model="dinov3_vitb16", source="local",
                              weights=weights, pretrained=True)
    for param in backbone.parameters():
        param.requires_grad = False
    return backbone


def build_projection_head(embed, d_model, fpn=False):
    """Trainable head mapping DINOv3 patch features to the d_model-dim traversability feature space.
    The FPN head is used for the DeepLab-style baseline (d_model=1)."""
    if fpn or d_model < 16:
        return FPN(embed, [2, 4, 23, 3], d_model)
    if d_model == 16:
        return nn.Sequential(nn.Conv2d(embed, 256, kernel_size=1, stride=1, bias=False),
                             nn.BatchNorm2d(256),
                             nn.ReLU(),
                             nn.Conv2d(256, 64, kernel_size=3, stride=1, padding=1, bias=False),
                             nn.BatchNorm2d(64),
                             nn.ReLU(),
                             nn.Conv2d(64, 16, kernel_size=1, stride=1, padding=0, bias=False))
    if d_model == 64:
        return nn.Sequential(nn.Conv2d(embed, 256, kernel_size=1, stride=1, bias=False),
                             nn.BatchNorm2d(256),
                             nn.ReLU(),
                             nn.Conv2d(256, 64, kernel_size=1, stride=1, padding=0, bias=False))
    return nn.Sequential(nn.Conv2d(embed, d_model, kernel_size=1, stride=1, bias=False))


class MultimodalContrastiveLearningModule(nn.Module):
    """Frozen DINOv3 backbone + trainable projection head (the visual network of COTRATE).

    forward() returns the projected features at input resolution and the raw DINOv3 patch features
    (the latter are what the feature replay stores).
    """

    def __init__(self, cfg):
        super().__init__()
        self.d_model = cfg.decoder.d_model
        self.backbone = build_dinov3(cfg.dinov3_repo, cfg.dinov3_weights)
        self.embed = DINOV3_EMBED_DIM
        self.projection_vision = build_projection_head(self.embed, cfg.decoder.d_model, cfg.decoder.fpn)
        # the FPN head consumes the last 5 DINOv3 blocks, the conv heads only the last one
        self.use_fpn = isinstance(self.projection_vision, FPN)

    def forward(self, img, replaced_features=None, replacement_idx=None):
        """replaced_features (N, C) overwrite the backbone features at the grid positions where replacement_idx != -1
        (feature cut-mix, see Trainer)."""
        if self.use_fpn:
            adapter_feat = torch.stack(self.backbone.get_intermediate_layers(img, n=5, reshape=True))
        else:
            adapter_feat = self.backbone.get_intermediate_layers(img, n=1, reshape=True)[0]
            if replaced_features is not None:
                adapter_feat = adapter_feat.permute(0, 2, 3, 1)
                adapter_feat[replacement_idx != -1] = replaced_features
                adapter_feat = adapter_feat.permute(0, 3, 1, 2)
        proj_feat = self.projection_vision(adapter_feat)
        proj_feat = torch.nn.functional.interpolate(proj_feat, size=img.shape[-2:], mode='bilinear')
        return proj_feat, adapter_feat


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """Loads a training checkpoint. The unused `transform` parameter of older checkpoints is dropped."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() if k != 'transform'}
    model.load_state_dict(state_dict, strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if (scheduler is not None) and ('scheduler_state_dict' in checkpoint):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return model, optimizer, checkpoint['epoch'], scheduler
