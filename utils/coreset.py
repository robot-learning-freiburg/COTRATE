import torch
from torch_cluster import fps


def compute_coreset(features, coreset_type, coreset_budget):
    """Selects ~`coreset_budget` representative features by farthest point sampling ("cfps", used by
    COTRATE) or at random ("random"). Used for the anchor features and the replay buffer."""
    if coreset_type == "random":
        indices = torch.randperm(len(features))[:coreset_budget]
        features = features[indices]
    elif coreset_type == "cfps":
        batch = torch.zeros(features.shape[0]).to(features.device).long()
        index = fps(features, batch, ratio=coreset_budget / features.shape[0], random_start=False)
        features = features[index]
    else:
        raise ValueError(f"Unknown coreset type {coreset_type}")

    return features
