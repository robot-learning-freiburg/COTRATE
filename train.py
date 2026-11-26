import json
import math
import os

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import wandb
from PIL import Image

from losses import RankingFeatureLoss
from utils.coreset import compute_coreset
from utils.denorm import Denormalize
from utils.evaluation import TerrainMean, compute_final_scores
from utils.imost import ImostDataBuffer
from utils.infocva import InfoVAE
from utils.segmentation_metric import SegmentationMetricAccumulator
from utils.vis_utils import visualize_recon


class Trainer(object):
    """Training, validation and inference of COTRATE (alignment loss + feature replay) and its baselines
    (no replay, image replay, IMOST, VAE replay, ensemble, joined training)."""

    def __init__(self, cfg):
        self.loss_fct = {}
        self.loss_weight = {}
        self.denorm = Denormalize()  # used to denorm images in validation

        # L_replay: MSE between the current score of the stored replay features and their stored target
        if cfg.cs_replay > 0 or cfg.vae_replay > 0:
            self.loss_fct['hat_loss_m'] = nn.MSELoss(reduction='mean')
            self.loss_weight['hat_loss_m'] = cfg.hat_loss_m

        # L_align: anchor-based traversability alignment loss
        self.ranking_loss = RankingFeatureLoss(cos_feature_space=cfg.rank.cos_feature_space,
                                               vanilla_dl_space=cfg.rank.vanilla_dl_space,
                                               no_indices=cfg.rank.no_indices, sel_type=cfg.rank.sel_type)

        self.num_epochs = cfg.num_epochs
        self.device = cfg.device
        self.debug = cfg.debug
        self.output_dir = cfg.output_dir
        self.print_interval = cfg.print_interval
        self.cos_feature_space = cfg.rank.cos_feature_space
        self.vanilla_dl_space = cfg.rank.vanilla_dl_space
        self.no_indices = cfg.rank.no_indices
        self.sel_type = cfg.rank.sel_type
        self.cs_replay = cfg.cs_replay
        self.replay_method = cfg.replay_method
        self.vae_replay = cfg.vae_replay
        self.r_ema = cfg.replay_ema
        self.cut_mix = (cfg.cut_mix == "feature")
        self.feature_grid = cfg.data.image_size // 16  # DINOv3 patch grid
        self.replay_target = None
        self.increment = cfg.increment
        self.save_pred = cfg.save_pred
        self.imost_buffer = None
        self.global_iter = 0

        # ensemble baseline: every `switch_interval` iterations, pick which head trains on the next chunk
        ensemble_cfg = getattr(cfg, "ensemble", None)
        self.ensemble = ensemble_cfg is not None and ensemble_cfg.enabled
        if self.ensemble:
            self.ensemble_switch_interval = ensemble_cfg.switch_interval
            self.ensemble_buffer = []

        # per-terrain min/max/mean score of the training data, used for evaluation
        folder_file = map_data_split_to_folder(cfg.data.data_split) if "inc" in cfg.data.data_split else cfg.data.data_split
        self.order_file = os.path.join(cfg.data.data_path, "ImageSets", folder_file, f"{cfg.masks.scores}_order.json")
        if os.path.exists(self.order_file):
            with open(self.order_file, "r") as f:
                self.order = json.load(f)
            print("Loaded order file", self.order_file)
        else:
            print("Computing statistics of labels necessary", self.order_file)
            self.order = None

        self.recompute_target = False
        self.feature_proto_new = None
        self.feature_proto = None

        if self.r_ema > 0:
            self.feature_buffer = []
            self.cs_type = cfg.cs_type
            self.len_org_proto = cfg.replay_budget

        if self.replay_method == 'imost':
            self.imost = ImostDataBuffer()

        if self.vae_replay > 0:
            self.vae = InfoVAE(self.output_dir, device=self.device)

    def compute_order(self, train_loader):
        """Computes min/max/mean/std of the scores of every terrain (stored in the order file)."""
        self.order = {}

        for idx, (_, input) in enumerate(train_loader):
            terrain = input[1]
            mask = input[2][1]
            flatten_mask = mask.view(mask.size(0), -1)
            img_max = flatten_mask.max(dim=1)[0]
            masked_for_min = torch.where(flatten_mask == -1, torch.tensor(float('inf'), device=mask.device), flatten_mask)
            img_min = masked_for_min.min(dim=1)[0]
            masked = torch.where(flatten_mask == -1, torch.tensor(float('nan'), device=mask.device), flatten_mask)
            mean = torch.nanmean(masked, dim=1)
            if torch.isinf(img_min).any():
                continue
            for idx, t in enumerate(terrain):
                if t in self.order:
                    if self.order[t]["min"] > img_min[idx]:
                        self.order[t]["min"] = img_min[idx].item()
                    if self.order[t]["max"] < img_max[idx]:
                        self.order[t]["max"] = img_max[idx].item()
                else:
                    self.order[t] = {}
                    self.order[t]["min"] = img_min[idx].item()
                    self.order[t]["max"] = img_max[idx].item()
                    self.order[t]["mean"] = []

                self.order[t]["mean"].append(mean[idx].item())

        for terrain in self.order:
            scores = self.order[terrain]["mean"]
            self.order[terrain]["mean"] = sum(scores) / len(scores)
            self.order[terrain]["std"] = math.sqrt(sum((x - self.order[terrain]["mean"])**2 for x in scores) / len(scores))

        with open(self.order_file, "w") as f:
            json.dump(self.order, f, indent=4)

    def model_forward(self, model, input, train=True, replay=False, anchor=None):
        """Forward pass and loss. input = [image, terrain, (segment mask, score mask)]; anchor = anchor
        images/scores/masks. Returns (total loss, loss dict, output dict for validation)."""
        output = {}

        img_anchor, _, sam_mask_anchor = anchor[0], anchor[1], anchor[2]

        # convert masks to unique identifiers in batch, leaving 0 and -1 unchanged
        sam_mask = input[2][0].to(self.device)
        sam_mask_0 = sam_mask == 0
        sam_mask_1 = sam_mask == -1
        offsets = (torch.arange(1, sam_mask.shape[0] + 1).view(sam_mask.shape[0], 1, 1) * 1000).to(self.device)
        sam_mask += offsets
        sam_mask[sam_mask_1] = -1
        sam_mask[sam_mask_0] = 0

        score_mask = input[2][1].to(self.device)
        masks = [sam_mask, score_mask]
        images = input[0].to(self.device)

        # feature cut-mix: segments without a score get the score of a randomly drawn replay feature,
        # and the backbone feature at these positions is replaced by that replay feature
        replaced_features, replacement_idx = None, None
        if self.cut_mix and (self.replay_target is not None) and train:
            invalid_positions = (masks[1] == -1) & (masks[0] > 0)
            non_loss_features = nn.functional.interpolate(invalid_positions.unsqueeze(0).float(), size=(self.feature_grid, self.feature_grid), mode='nearest')[0]

            weights = torch.ones(self.feature_proto.shape[0] + 1)
            weights[0] = 5  # draw "no replacement" 5x more likely
            probs = weights / weights.sum()

            samples = torch.multinomial(probs, num_samples=non_loss_features.shape[0]*non_loss_features.shape[1]*non_loss_features.shape[2], replacement=True).view(non_loss_features.shape).to(non_loss_features.device)
            replacement_idx = (non_loss_features * samples) - 1
            replaced_features = self.feature_proto[replacement_idx[replacement_idx != -1].int()]

            replaced_scores = nn.functional.interpolate(replacement_idx.unsqueeze(0).float(), size=(sam_mask.shape[1], sam_mask.shape[2]), mode='nearest')[0]
            valid_indices = replaced_scores[replaced_scores != -1]
            masks[1][replaced_scores != -1] = self.replay_target[valid_indices.int()][:, 0, 0]

        # anchor features come from the current model, without gradient
        with torch.no_grad():
            dino_feat_anchor, _ = model(img_anchor)
            dino_feat_anchor = dino_feat_anchor.permute(0, 2, 3, 1)[sam_mask_anchor != -1]
        if replaced_features is not None:
            dino_feat, vit_features = model(images, replaced_features=replaced_features, replacement_idx=replacement_idx)
        else:
            dino_feat, vit_features = model(images)

        # (re)compute the target scores of the replay features with the current model
        if (replay and self.replay_target is None) or self.recompute_target:
            self.assign_proto()
            if self.feature_proto is not None:
                print(f"Computing score of {self.feature_proto.shape[0]} prototypes!")
                self.replay_target = self.compute_target_proto(model, features_anchor=dino_feat_anchor).detach()
            self.recompute_target = False

        recon_replay = None
        if replay and self.replay_target is not None:
            recon_replay = self.compute_target_proto(model, features_anchor=dino_feat_anchor)

        total_loss, losses_dict = self.compute_losses(dino_feat=dino_feat, dino_anchor=dino_feat_anchor,
                                                      recon_replay=recon_replay, masks=masks)

        # collect the DINOv3 features of the labelled pixels for the replay buffer
        if self.r_ema > 0 and train:
            sam_mask_inter = torch.nn.functional.interpolate(sam_mask.unsqueeze(0).float(), size=vit_features.shape[-2:], mode='nearest')[0]
            if self.replay_method == "imost":
                vit_features_pos = vit_features.permute(0, 2, 3, 1)
                mask = (sam_mask_inter != -1)
                for b in range(vit_features_pos.shape[0]):
                    self.feature_buffer.append(vit_features_pos[b][mask[b]])
            else:
                vit_features_pos = vit_features.permute(0, 2, 3, 1)[sam_mask_inter != -1]
                self.feature_buffer.append(vit_features_pos)

        # VAE replay baseline: train the generative model on the labelled features
        if self.vae_replay > 0 and train:
            sam_mask_inter = torch.nn.functional.interpolate(sam_mask.unsqueeze(0).float(), size=vit_features.shape[-2:], mode='nearest')[0]
            vit_features_pos = vit_features.permute(0, 2, 3, 1)[sam_mask_inter != -1]
            total_loss += self.vae(vit_features_pos) * self.vae_replay

        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print("LOSS is NAN", losses_dict, input[1])
            total_loss = torch.tensor(0.0, device=total_loss.device)

        if not train:
            output['sam_mask'] = masks[0]
            output['score_mask'] = masks[1]
            output['dino_feat'] = dino_feat
            output['anchor_feat'] = dino_feat_anchor

        return total_loss, losses_dict, output

    def compute_target_proto(self, model, features_anchor=None):
        """Scores the replay features (projected by the current model) against the anchor features."""
        dino_replay_feat = model.projection_vision(self.feature_proto.unsqueeze(2).unsqueeze(3))
        replay_output = {'anchor_feat': features_anchor, 'dino_feat': dino_replay_feat}
        return compute_final_scores(replay_output, cos_feature_space=self.cos_feature_space,
                                    vanilla_dl_space=self.vanilla_dl_space,
                                    no_indices=self.no_indices, sel_type=self.sel_type)

    def assign_proto(self):
        if self.feature_proto_new is not None:
            self.feature_proto = self.feature_proto_new.detach().clone()
            self.feature_proto_new = None

    def compute_cs_update(self):
        """Updates the replay buffer: coreset of the features seen since the last update plus the old buffer."""
        if len(self.feature_buffer) == 0:
            return
        if self.feature_proto is not None:
            new_features = torch.cat((torch.cat(self.feature_buffer), self.feature_proto))
        else:
            new_features = torch.cat(self.feature_buffer)
        self.feature_proto_new = compute_coreset(new_features, self.cs_type, self.len_org_proto)
        self.feature_buffer = []

    def compute_losses(self, dino_feat, dino_anchor, recon_replay, masks):
        losses = {}
        total_loss = torch.tensor(0.).to(self.device)

        if 'hat_loss_m' in self.loss_fct and recon_replay is not None:
            hat_loss_m = self.loss_fct['hat_loss_m'](recon_replay[:self.len_org_proto], self.replay_target.detach().clone()[:self.len_org_proto])
            total_loss += (hat_loss_m * self.loss_weight['hat_loss_m'])
            losses['hat_loss_m'] = hat_loss_m * self.loss_weight['hat_loss_m']

        ranking_loss = self.ranking_loss(dino_anchor, dino_feat, mask=masks)
        total_loss += ranking_loss
        losses['ranking_feature_loss'] = ranking_loss

        return total_loss, losses

    def train(self, model, train_dataloader, optimizer, scheduler, epoch, anchor=None, replay_dataloader=None):
        """One epoch. Every 2nd iteration one image of the replay dataloader (image replay / IMOST) is
        swapped into the batch, and every `replay_ema` iterations the replay buffer is updated."""
        model.train()
        filenames = []
        if self.replay_method == "imost":
            self.feature_buffer = []

        for index, (filename, input) in enumerate(train_dataloader):
            self.global_iter += 1

            if self.ensemble:
                with torch.no_grad():
                    self.ensemble_buffer.append(model.embed_batch(input[0].to(self.device)))
                if self.global_iter % self.ensemble_switch_interval == 1:
                    buffer_embedding = torch.stack(self.ensemble_buffer).mean(dim=0)
                    self.ensemble_buffer = []
                    head_idx, is_new = model.select_head(buffer_embedding, self.global_iter)
                    print(f"[Ensemble] iter {self.global_iter}: switched to head {head_idx} (new/recycled={is_new})")
                    if not self.debug:
                        wandb.log({"ensemble_active_head": head_idx, "ensemble_new_head": int(is_new), "inc": self.increment})

            if replay_dataloader and self.global_iter % 2 == 0:
                try:
                    m_input = next(mem_iter)[1]
                except:
                    mem_iter = iter(replay_dataloader)
                    m_input = next(mem_iter)[1]

                rand_index = torch.randperm(input[0].shape[0])[0]  # single random index
                input[0][rand_index] = m_input[0]
                input[1][rand_index] = m_input[1]
                input[2][0][rand_index, ...] = m_input[2][0]
                input[2][1][rand_index, ...] = m_input[2][1]
                filename[rand_index] = None

            if self.r_ema > 0 and self.global_iter % self.r_ema == 0:
                if self.cs_replay > 0:
                    self.compute_cs_update()
                    self.recompute_target = True
                elif self.replay_method == "imost" and len(self.feature_buffer) > 0 and len(filenames) > 0:
                    print("IMOST update!")
                    self.feature_buffer = [b for f, b in zip(filenames, self.feature_buffer) if f != None]
                    filenames_sorted = [f for f in filenames if f != None]
                    selected_paths = self.imost.compute_imost_update(filenames_sorted, self.feature_buffer)
                    if replay_dataloader is not None:
                        replay_dataloader.dataset.set_replay_ids(selected_paths)
                    else:
                        self.imost_buffer = selected_paths
                    filenames = []
                    self.feature_buffer = []
                elif self.vae_replay > 0:
                    self.feature_proto_new = self.vae.random_gen(num_recall=self.len_org_proto)
                    self.recompute_target = True

            if self.replay_method == "imost":
                filenames.extend(filename)

            replay_step = (self.cs_replay > 0 and index % self.cs_replay == 0) or (self.vae_replay > 0 and index % self.vae_replay == 0)
            total_loss, losses_dict, _ = self.model_forward(model, input, replay=replay_step, anchor=anchor)

            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print("Skipping batch: NaN/Inf loss")
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            if not self.debug:
                log_dict = {"Train_loss_total": total_loss.item(), "epoch": epoch, "lr": round(scheduler.get_last_lr()[-1], 10), "inc": self.increment}
                if 'hat_loss_m' in losses_dict:
                    log_dict["Train_hat_loss_m"] = losses_dict['hat_loss_m'].item()
                log_dict["Train_ranking_feature_loss"] = losses_dict['ranking_feature_loss'].item()
                wandb.log(log_dict)
            if (index + 1) % self.print_interval == 0:
                print(f'Epoch [{epoch + 1}/{self.num_epochs}], Iter [{index + 1}/{len(train_dataloader)}], Loss total: {total_loss.item():.4f})')

        return model, optimizer

    def validate(self, model, val_dataloader, epoch, anchor=None):
        """Validation loss and rank correlation (Kendall tau / Spearman rho) between the mean predicted
        score of each terrain and its mean footprint score."""
        model.eval()

        terrain_mean = TerrainMean(self.order)
        seg_metric_val = SegmentationMetricAccumulator(order=self.order, gt_labels=False)
        total_loss_avg = torch.tensor(0.0).to(self.device)

        with torch.no_grad():
            for index, (_, input) in enumerate(val_dataloader):
                total_loss, losses_dict, output = self.model_forward(model, input, train=False, anchor=anchor)
                total_loss_avg += total_loss

                score = compute_final_scores(output, cos_feature_space=self.cos_feature_space,
                                             vanilla_dl_space=self.vanilla_dl_space,
                                             no_indices=self.no_indices, sel_type=self.sel_type)

                terrain_mean(score, input[1], mask=input[2][0].to(self.device))
                seg_metric_val.update(score, input[1], mask=input[2][0].to(self.device))

                if ((epoch + 1 == self.num_epochs) and (index < 1)):  # visualise only at the end of training
                    if not self.debug:
                        print("Visualizing predictions!")
                        gt = input[2][1].to(self.device)
                        raw_images = visualize_recon(self.denorm(input[0]), score)
                        wandb.log({"raw_predictions": [wandb.Image(raw_images[i], caption=input[1][i]) for i in range(len(raw_images))], "epoch": epoch, "inc": self.increment})
                        gt_images = visualize_recon(self.denorm(input[0]), gt)
                        wandb.log({"gt_image": [wandb.Image(gt_images[i], caption=input[1][i]) for i in range(len(gt_images))], "epoch": epoch, "inc": self.increment})

                if (index + 1) % self.print_interval == 0:
                    print(f'Val Epoch [{epoch + 1}/{self.num_epochs}], Iter {index + 1}/{len(val_dataloader)}')

            tau, p_value_tau, rho, p_value_rho, value_range, mae = terrain_mean.evaluate()
            seg_metric_val.compute(log_wandb=(not self.debug), scene_id=0, increment=self.increment)

            total_loss_avg = total_loss_avg / len(val_dataloader)
            wand_log = {"Val_total_loss": total_loss_avg.item(),
                        "tau": tau, "rho": rho, "p_value_tau": p_value_tau, "p_value_rho": p_value_rho, "range": value_range,
                        "mae": mae, "epoch": epoch, "inc": self.increment}

            if not self.debug:
                wandb.log(wand_log)
            print(f'Epoch [{epoch + 1}/{self.num_epochs}], Validation Loss: {total_loss_avg.item():.4f}')

    def inference(self, model, test_dataloader, wandb_log=False, anchor=None, seg_metrics=None):
        """Predicts traversability for the test set, computes the segmentation metrics against the
        ground-truth terrain labels and optionally saves the predictions (cfg.save_pred / --test)."""
        model.eval()

        img_anchor, _, sam_mask_anchor = anchor[0], anchor[1], anchor[2]
        dino_feat_anchor, _ = model(img_anchor)
        dino_feat_anchor = dino_feat_anchor.permute(0, 2, 3, 1)[sam_mask_anchor != -1]

        cmap = matplotlib.colormaps["gist_rainbow_r"]

        for index, (id, input) in enumerate(test_dataloader):
            images = input[0].to(self.device)

            if not self.save_pred and torch.all(input[2][1] == -1):
                continue

            dino_feat, _ = model(images)
            output = {'dino_feat': dino_feat, 'anchor_feat': dino_feat_anchor}
            score = compute_final_scores(output, cos_feature_space=self.cos_feature_space,
                                         vanilla_dl_space=self.vanilla_dl_space).detach()

            if not seg_metrics[0].skip_eval:
                if not torch.all(input[2][1] == -1):
                    for seg_metric in seg_metrics:
                        seg_metric.update(score, input[2][1])

            if wandb_log and index < 1 and not self.debug:
                vis = visualize_recon(self.denorm(input[0]), score)
                wandb.log({"test_images": [wandb.Image(vis[i], caption=input[1][i]) for i in range(len(vis))], "inc": self.increment})

            if self.save_pred:
                for i in range(len(score)):
                    outpath1 = f'{self.output_dir}/visual_predictions/{id[i]}'
                    outpath2 = f'{self.output_dir}/raw_predictions/{id[i]}'
                    os.makedirs(os.path.dirname(outpath1), exist_ok=True)
                    os.makedirs(os.path.dirname(outpath2), exist_ok=True)
                    visual_image = cmap(score[i].detach().cpu().numpy())[..., :3]
                    img2 = Image.fromarray((visual_image * 255).astype(np.uint8))
                    img_denorm = Image.fromarray(self.denorm(input[0][i]).permute(1, 2, 0).cpu().numpy().astype(np.uint8))
                    Image.blend(img2, img_denorm, 0.5).save(outpath1)
                    tensor_uint8 = (score[i] * 255).clamp(0, 255).byte()
                    Image.fromarray(tensor_uint8.cpu().numpy()).save(outpath2)

            if (index + 1) % self.print_interval == 0:
                print(f'Iter {index + 1}/{len(test_dataloader)}')
                if (not self.save_pred and seg_metrics[0].skip_eval) or self.debug:
                    break

        if not seg_metrics[0].skip_eval:
            for seg_metric in seg_metrics:
                seg_metric.compute_multi_bins(log_wandb=(wandb_log and not self.debug), scene_id=0, increment=self.increment)

    def save_protos(self):
        """Stores the replay buffer so that the next increment (or a later run) can continue from it."""
        if self.r_ema > 0:
            torch.save(self.feature_proto, f"{self.output_dir}/protos.pt")


def map_data_split_to_folder(data_split: str) -> str:
    """Maps an incremental data_split (inc0 ... inc8) to the folder of the joined split that holds the order file (all).
    Older split names (incv170 -> allv17) still work."""
    data_split = data_split.lower()
    if data_split.startswith("incv"):
        return f"allv{data_split[4:-1]}"
    return "all"
