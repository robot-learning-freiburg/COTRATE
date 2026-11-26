import re

import numpy as np
import torch
import wandb


class SegmentationMetricAccumulator:

    def __init__(self, ignore_index=0, gt_labels=True, order=None, terrain_classes=None, path=None, all_terrains=False, base_classes=None, old_classes=None, novel_classes=None, new_classes=None):
        self.ignore_index = ignore_index
        self.y_true_all = []
        self.y_pred_all = []
        if gt_labels:
            assert terrain_classes is not None
        
        self.order = order
        self.all_terrains = all_terrains
        self.base_classes = base_classes
        self.old_classes = old_classes
        self.new_classes = new_classes
        self.novel_classes = novel_classes

        self.processed_classes = []

        if not gt_labels or all_terrains:
            terrain_classes = [list(self.order.keys())]

        for d in terrain_classes:
            # Only use visible terrains
            visible_terrains = list(set(d) & set(list(self.order.keys())))
            terrain_to_idx = {t: i for i, t in enumerate(visible_terrains)}

            # Extract min/max values
            min_vals = np.asarray([self.order[t]['min'] for t in visible_terrains])
            max_vals = np.asarray([self.order[t]['max'] for t in visible_terrains])
            mean_vals = np.asarray([self.order[t]['mean'] for t in visible_terrains])
            std_vals = np.asarray([self.order[t]['std'] for t in visible_terrains])
            std_vals2 = np.full_like(std_vals, std_vals.mean())

            # Optional: remap integer codes to indices
            if gt_labels and path is not None:
                file = f"{path}/label_colors.txt"
                with open(file, "r") as f:
                    lines = f.readlines()

                # Remove trailing newlines
                lines = [line.strip() for line in lines]
                label_ids = [re.sub(r'[0-9\s]', '', s) for s in lines]
                remap_dict = {i: visible_terrains.index(terrain) for i, terrain in enumerate(label_ids) if terrain in visible_terrains}
                if len(remap_dict) == 0:
                    self.skip_eval = True
                    print("couldn't find any", label_ids, d)
                    return 
                remap_tensor = torch.zeros(len(label_ids), dtype=torch.long) - 1
                for k, v in remap_dict.items():
                    remap_tensor[k] = v

            else:
                remap_dict = {}
                remap_tensor = None

            # Store results
            self.processed_classes.append({
                "terrains": visible_terrains,
                "min_vals": min_vals,
                "max_vals": max_vals,
                "mean_vals": mean_vals,
                "std_vals": std_vals,
                "mstd_vals": std_vals2,
                "terrain_to_idx": terrain_to_idx,
                "remap_dict": remap_dict,
                "remap_tensor": remap_tensor
            })


        self.saved_scenes_metrics = {'prec': [], 'recall': [], 'f1': [], 'iou': [], 'fpr': [], 'fnr': [], 'ae': [], 'prec_bin': [], 'recall_bin': [], 'f1_bin': [], 'iou_bin': [], 
                                     'fpr_bin': [], 'fnr_bin': [], 'cost_chosen_path': [], 'acc': [], 'acc_bin': []}
        
        self.saved_scenes_class_metrics = {}
        
        self.gt_labels = gt_labels
        self.skip_eval = False

    def confusion_matrix_from_ranges(self, true_idx, pred_mask, processed_classes, method):
        n_classes = len(processed_classes['terrain_to_idx'])

        if method == "minmax":
            in_range = np.stack([(pred_mask >= (processed_classes['mean_vals'][i] - 0.15)) & (pred_mask <= (processed_classes['mean_vals'][i] + 0.15))
                                for i in range(n_classes)]) 
        elif method == "msms":
            in_range = np.stack([(pred_mask >= (processed_classes['mean_vals'][i] - processed_classes['std_vals'][i])) & (pred_mask <= (processed_classes['mean_vals'][i] + processed_classes['std_vals'][i]))
                                for i in range(n_classes)]) 
        else:
            in_range = np.stack([(pred_mask >= (processed_classes['mean_vals'][i] - 2*processed_classes['std_vals'][i])) & (pred_mask <= (processed_classes['mean_vals'][i] + 2*processed_classes['std_vals'][i]))
                                for i in range(n_classes)]) 

        # Confusion matrix
        confusion = torch.zeros((n_classes, 2, 2), dtype=torch.int64)

        # Fill confusion matrix: allow multiple matches
        for t in range(n_classes):
            mask_gt = (true_idx == t)
            confusion[t, 1, 1] = (mask_gt & in_range[t]).sum()
            confusion[t, 0, 0] = (~mask_gt & ~in_range[t]).sum()
            confusion[t, 1, 0] = (mask_gt & ~in_range[t]).sum()
            if true_idx.ndim > 1:
                confusion[t, 0, 1] = (~mask_gt & in_range[t] & ~in_range[true_idx[0]]).sum()
            elif self.gt_labels:
                confusion[t, 0, 1] = (~mask_gt & in_range[t] & ~in_range[true_idx, torch.arange(in_range.shape[1])]).sum()

        return confusion

    def update(self, y_pred, y_true, mask=None):
        """
        y_true: ground truth (H, W)
        y_pred: predicted class labels (H, W)
        """
        if isinstance(y_true, list):
            # image wise labels
            assert mask is not None
            for i, terrain in enumerate(y_true):
                mask[i] = torch.where(mask[i] > 0, self.processed_classes[0]["terrain_to_idx"][terrain], 0)
            y_true = mask

        y_true = y_true.flatten()
        y_pred = y_pred.flatten()

        mask = (y_true != self.ignore_index) & (y_true != -1)
        y_true = y_true[mask]
        y_pred = y_pred[mask]

        self.y_true_all.append(y_true.detach().cpu().numpy())
        self.y_pred_all.append(y_pred.detach().cpu().numpy())

    def compute(self, log_wandb, scene_id=0, increment=0, bin_bin=False, method="minmax"):

        if len(self.y_true_all) == 0: 
            return {}

        y_true = np.concatenate(self.y_true_all)
        y_pred = np.concatenate(self.y_pred_all)

        if self.gt_labels:
            y_true = self.processed_classes[scene_id]["remap_tensor"][y_true]
            mask = y_true != -1
            y_true = y_true[mask]
            y_pred = y_pred[mask]

        processed_classes_scene = self.processed_classes[scene_id]


        cm = self.confusion_matrix_from_ranges(y_true, y_pred, processed_classes_scene, method=method)
        
        p, p2, precision, recall, f1, iou, fpr, fnr, mean_acc = [], [], [], [], [], [], [], [], []

        for c in cm:
            tp = c[1,1]
            fp = c[0,1]
            fn = c[1,0]
            tn = c[0,0]
            p.append(tp + fn)
            p2.append(tp + fp)

            precision.append(tp / (tp + fp + 1e-8))
            recall.append(tp / (tp + fn + 1e-8))
            f1.append(2 * precision[-1] * recall[-1] / (precision[-1] + recall[-1] + 1e-8))
            iou.append(tp / (tp + fp + fn + 1e-8))
            fpr.append(fp / (fp + tn + 1e-8)) # false positive rate
            fnr.append(fn / (fn + tp + 1e-8))
            mean_acc.append((tp + tn) / c.sum())
        
        precision = np.stack(precision)
        recall = np.stack(recall)
        p = np.stack(p)
        p2 = np.stack(p2)
        f1 = np.stack(f1)
        iou = np.stack(iou)
        fpr = np.stack(fpr)
        fnr = np.stack(fnr)
        acc = np.stack(mean_acc)

        mean_precision = np.nanmean(precision[p2 != 0])
        mean_recall =  np.nanmean(recall[p != 0])
        mean_f1 = np.nanmean(f1[p != 0])
        mean_iou = np.nanmean(iou[p != 0])
        mean_fpr = np.nanmean(fpr[p != 0])
        mean_fnr = np.nanmean(fnr[p != 0])
        mean_acc = np.nanmean(acc[p != 0])

        if bin_bin:

            self.saved_scenes_metrics['prec_bin'].append(mean_precision)
            self.saved_scenes_metrics['recall_bin'].append(mean_recall)
            self.saved_scenes_metrics['f1_bin'].append(mean_f1)
            self.saved_scenes_metrics['iou_bin'].append(mean_iou)
            self.saved_scenes_metrics['fpr_bin'].append(mean_fpr)
            self.saved_scenes_metrics['fnr_bin'].append(mean_fnr)
            self.saved_scenes_metrics['acc_bin'].append(mean_acc)

            results = {
                "prec_bin": mean_precision,
                "recall_bin": mean_recall,
                "f1_bin": mean_f1,
                "iou_bin": mean_iou,
                "fpr_bin": mean_fpr,
                "fnr_bin": mean_fnr,
                "acc_bin": mean_acc,
                "inc": increment,
                "scene": scene_id,
                "inc_scene": float(f"{increment}.{scene_id}") * 10
            }

        else:

            self.saved_scenes_metrics['prec'].append(mean_precision)
            self.saved_scenes_metrics['recall'].append(mean_recall)
            self.saved_scenes_metrics['f1'].append(mean_f1)
            self.saved_scenes_metrics['iou'].append(mean_iou)
            self.saved_scenes_metrics['fpr'].append(mean_fpr)
            self.saved_scenes_metrics['fnr'].append(mean_fnr)
            self.saved_scenes_metrics['acc'].append(mean_acc)

            results = {
                "prec": mean_precision,
                "recall": mean_recall,
                "f1": mean_f1,
                "iou": mean_iou,
                "novel_iou": [],
                "base_iou": [],
                "new_iou": [],
                "old_iou": [],
                "fpr": mean_fpr,
                "fnr": mean_fnr,
                "acc": mean_acc,
                "inc": increment,
                "scene": scene_id,
                "inc_scene": float(f"{increment}.{scene_id}") * 10
            }

            indices = np.asarray(list(processed_classes_scene['terrain_to_idx'].values()), dtype=int)
            keys = np.asarray(list(processed_classes_scene['terrain_to_idx'].keys()))
            
            values = iou[indices]
            mask = p[indices] != 0
            keys = keys[mask]
            values = values[mask]

            for k, v in zip(keys, values):
                if k in self.saved_scenes_class_metrics:
                    self.saved_scenes_class_metrics[k].append(v)
                else:
                    self.saved_scenes_class_metrics[k] = [v]
                results[f'iou_{k}'] = v
                if self.base_classes is not None:
                    if k in self.base_classes:
                        results[f'base_iou'].append(v)
                    if k in self.novel_classes:
                        results[f'novel_iou'].append(v)
                    if k in self.old_classes:
                        results[f'old_iou'].append(v)
                    if k in self.new_classes:
                        results[f'new_iou'].append(v)
            
            results[f'new_iou'] = np.nanmean(results[f'new_iou'])
            results[f'base_iou'] = np.nanmean(results[f'base_iou'])
            results[f'novel_iou'] = np.nanmean(results[f'novel_iou'])
            results[f'old_iou'] = np.nanmean(results[f'old_iou'])
            
        if self.gt_labels:
            results = {f"{k}_gt": v for k, v in results.items()}
        
        if self.all_terrains:
            results = {f"{k}_at": v for k, v in results.items()}

        if method == 'ms':
            results = {f"ms_{k}": v for k, v in results.items()}
        elif method == 'msms':
            results = {f"msms_{k}": v for k, v in results.items()}

        if log_wandb:
            wandb.log(results)
        else:
            print(results)

        return results
    
    def reset(self):
        self.y_true_all = []
        self.y_pred_all = []

    def compute_multi_bins(self, log_wandb, scene_id, increment):
        self.compute(log_wandb, scene_id, increment, method="minmax")
        self.compute(log_wandb, scene_id, increment, method="msms")
        self.compute(log_wandb, scene_id, increment, method="ms")
        self.reset()
