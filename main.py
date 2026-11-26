import argparse
import os
import warnings

import matplotlib
import numpy as np
import torch
import wandb
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from config import load_cfg
from data import RankingDatasetAccumulated
from models import MultimodalContrastiveLearningModule, EnsembleModel, load_checkpoint
from train import Trainer
from utils.segmentation_metric import SegmentationMetricAccumulator

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=RuntimeWarning)

parser = argparse.ArgumentParser(description="COTRATE: self-supervised online traversability estimation")
parser.add_argument("--cfg_path", required=True, type=str, help="Path to the config file.")
parser.add_argument("--increment", type=int, default=0,
                    help="Train: last increment, all increments 0..N are trained one after the other. "
                         "Test: the increment whose checkpoint is evaluated.")
parser.add_argument("--test", action="store_true", help="Evaluate the trained model and save its predictions.")
parser.add_argument("--debug", action="store_true", help="Quick local run without wandb and checkpoints.")


def save_checkpoint(model, optimizer, scheduler, ckpts_dir, epoch, num_epochs):
    checkpoint_path = os.path.join(ckpts_dir, 'model_final.pth' if epoch + 1 == num_epochs else 'model_intermediate.pth')
    print(f"Saving checkpoint at epoch {epoch + 1} in {checkpoint_path}")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict()
    }, checkpoint_path)


def main(args):
    cfg = load_cfg(args.cfg_path)
    cfg.debug = args.debug
    print(cfg.wandb.name)

    # The data split name ends with the first increment (e.g. inc0). With range_inc all increments
    # from there up to --increment are trained in one run; for testing only the given increment is used.
    if cfg.data.range_inc and args.increment >= 1 and not args.test:
        start = int(cfg.data.data_split[-1])
        range_inc_list = range(start, args.increment + 1 + start)
        args.increment = start
        cfg.data.data_split = cfg.data.data_split[:-1] + str(args.increment)
    elif not cfg.data.range_inc:
        range_inc_list = [args.increment]
    else:
        range_inc_list = [args.increment]
        cfg.data.data_split = cfg.data.data_split[:-1] + str(args.increment)
    cfg.increment = args.increment
    print(range_inc_list)

    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.cuda.set_device(0)  # choose the GPU with CUDA_VISIBLE_DEVICES
    torch.backends.cudnn.benchmark = False

    org_output_dir = cfg.output_dir + "/" + cfg.wandb.name
    cfg.output_dir = org_output_dir + "/" + cfg.data.data_split
    cfg.step = "test" if args.test else "train"
    cfg.save_pred = True if args.test else cfg.save_pred

    if not cfg.debug:
        if cfg.data.range_inc:
            cfg.wandb.name = cfg.wandb.name + "_" + f"rinc{range_inc_list[-1]}"
        else:
            cfg.wandb.name = cfg.wandb.name + "_" + cfg.data.data_split
        # a training run never overwrites an existing output folder
        os.makedirs(cfg.output_dir, mode=0o777, exist_ok=cfg.step != "train")
        wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, config=OmegaConf.to_container(cfg, resolve=True),
                   name=cfg.wandb.name, notes=cfg.wandb.notes)
    else:
        cfg.batch_size = 4
        cfg.data.num_workers = 0
        os.makedirs(cfg.output_dir, mode=0o777, exist_ok=True)

    if cfg.ensemble.enabled:
        model = EnsembleModel(cfg)
    else:
        model = MultimodalContrastiveLearningModule(cfg)
    model = model.to(cfg.device)

    dataset = RankingDatasetAccumulated
    train_dataset = dataset('train', cfg)
    replay_dataloader = None

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(train_dataset) * cfg.num_epochs)
    if args.increment > 0 or cfg.num_epochs == 1:
        lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1)
    epoch_start = 0

    if cfg.step == "test" and not cfg.debug:
        checkpoint = f"{cfg.output_dir}/model_final.pth"
        print(f"Loading {checkpoint}!")
        model, _, _, _ = load_checkpoint(checkpoint, model)

    trainer = Trainer(cfg)
    trained_classes, base_classes, novel_classes, new_classes, old_classes = [], [], [], [], []

    anchor = [x.to(cfg.device) for x in train_dataset.get_anchor_data()]

    for i in range_inc_list:

        trainer.increment = i

        if i != range_inc_list[0]:
            # next increment: fresh optimizer, own output folder, the model is carried over
            print("Reinit optimizer and lr scheduler")
            cfg.lr = 0.00001
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-3)
            epoch_start = 0
            cfg.data.data_split = cfg.data.data_split[:-1] + str(i)
            cfg.output_dir = org_output_dir + "/" + cfg.data.data_split
            trainer.output_dir = cfg.output_dir
            os.makedirs(cfg.output_dir, mode=0o777, exist_ok=True)
            print(f"switched to {cfg.output_dir} and {cfg.data.data_split}.")

        novel_replay_terrain = train_dataset.novel_terrain

        train_dataset = dataset('train', cfg)
        val_dataset = dataset('val', cfg)
        test_dataset = dataset('test', cfg)
        print("new classes", train_dataset.classes)

        val_batch_size = max(8, cfg.batch_size // 2)
        test_batch_size = max(16, cfg.batch_size // 2)

        shuffle = i == 0 and cfg.num_epochs > 1
        train_dataloader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=True, num_workers=cfg.data.num_workers, pin_memory=True)
        val_dataloader = DataLoader(val_dataset, batch_size=val_batch_size, shuffle=True, drop_last=False, num_workers=cfg.data.num_workers, pin_memory=True)
        test_dataloader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False, drop_last=False, num_workers=max(test_batch_size // 2, cfg.data.num_workers), pin_memory=True)

        # image replay / IMOST: dataloader over the stored images of previous increments
        if cfg.img_replay > 0 and (cfg.replay_method != "random" or i > 0):
            if replay_dataloader is not None:
                ids = replay_dataloader.dataset.get_replay_ids()
            elif trainer.imost_buffer is not None:
                ids = trainer.imost_buffer
            else:
                ids = []
            replay_dataset = dataset('replay', cfg, limit_terrain_images=cfg.replay_budget, novel_terrain_train=train_dataset.novel_terrain)
            replay_dataset.set_replay_ids(ids, random_method=cfg.replay_method == "random", novel_replay_terrain=novel_replay_terrain)
            if len(replay_dataset) > 0:
                replay_dataloader = DataLoader(replay_dataset, batch_size=1, shuffle=True, drop_last=True, num_workers=cfg.data.num_workers, pin_memory=True)

        if i != range_inc_list[0]:
            lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1)

        anchor = [x.to(cfg.device) for x in train_dataset.get_anchor_data()]

        if trainer.order is None and not cfg.step == "test":
            print("Computing order, this might take a bit.")
            trainer.compute_order(train_dataloader)

        if cfg.step == "train":
            trainer.r_ema = 0
            for epoch in range(epoch_start, cfg.num_epochs):
                # the replay buffer is only updated in the last epoch
                if epoch == cfg.num_epochs - 1:
                    trainer.r_ema = cfg.replay_ema
                model, optimizer = trainer.train(model, train_dataloader, optimizer, lr_scheduler, epoch, anchor=anchor, replay_dataloader=replay_dataloader)

                if (epoch + 1) % cfg.val_interval == 0 or (epoch + 1) == cfg.num_epochs:
                    print("saving checkpoint ", cfg.output_dir)
                    save_checkpoint(model, optimizer, lr_scheduler, cfg.output_dir, epoch, cfg.num_epochs)
                    trainer.validate(model, val_dataloader, epoch, anchor=anchor)

        # evaluation against the ground-truth terrain labels (base/old/new/novel = terrains by increment)
        trained_classes.extend(train_dataset.classes)
        old_classes.extend(train_dataset.classes)
        if i > 0:
            novel_classes.extend(train_dataset.classes)
            new_classes = [train_dataset.classes]
        elif i == 0:
            base_classes.extend(train_dataset.classes)
        print(len(base_classes), len(novel_classes), len(old_classes), len(new_classes))
        seg_metric = SegmentationMetricAccumulator(gt_labels=True, order=trainer.order, terrain_classes=[trained_classes], path=cfg.data.data_path, base_classes=base_classes, novel_classes=novel_classes, old_classes=old_classes, new_classes=new_classes)
        seg_metric2 = SegmentationMetricAccumulator(gt_labels=True, order=trainer.order, terrain_classes=[trained_classes], path=cfg.data.data_path, all_terrains=True, base_classes=base_classes, novel_classes=novel_classes, old_classes=old_classes, new_classes=new_classes)
        trainer.inference(model, test_dataloader, anchor=anchor, wandb_log=True, seg_metrics=[seg_metric, seg_metric2])
        trainer.save_protos()


if __name__ == "__main__":
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    main(parser.parse_args())
