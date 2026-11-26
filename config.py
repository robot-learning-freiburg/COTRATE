from omegaconf import OmegaConf

# Settings that are identical for all COTRATE experiments; a config only lists what differs.
DEFAULTS = OmegaConf.create({
    "data": {"limit_terrain_images": 10000, "image_size": 224, "num_workers": 8, "range_inc": True},
    "decoder": {"d_model": 64, "fpn": False},
    "rank": {"no_indices": 100, "sel_type": "cfps", "cos_feature_space": True, "vanilla_dl_space": False},
    "wandb": {"project": "COTRATE", "entity": None, "notes": ""},
    "ensemble": {"enabled": False, "n_heads": 20, "cd_new": 0.01, "switch_interval": 200},
    "num_epochs": 1,
    "batch_size": 2,
    "lr": 0.00001,
    "seed": 0,
    "val_interval": 1,
    "print_interval": 10,
    "device": "cuda",
    "output_dir": "output",
    "save_pred": False,
    "dinov3_repo": "third_party/dinov3",
    "dinov3_weights": "checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "cut_mix": None,            # "feature": score unlabelled segments with replayed features (COTRATE), "input": image cut-mix
    "img_replay": 0,            # image replay (and IMOST): 1 = on
    "replay_method": "random",  # which images are replayed: "random" or "imost"
    "vae_replay": 0,            # VAE replay baseline: replay every n-th iteration (0 = off)
    "cs_replay": 0,             # COTRATE feature replay: replay every n-th iteration (0 = off)
    "replay_budget": 0,         # number of stored replay features / images
    "replay_ema": 0,            # replay update interval in iterations
    "hat_loss_m": 0,            # weight of the replay loss
    "cs_type": "cfps",          # coreset selection for the replay features
})


def load_cfg(cfg_path):
    """Loads a config file on top of the defaults."""
    return OmegaConf.merge(DEFAULTS, OmegaConf.load(cfg_path))
