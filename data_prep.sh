#!/bin/bash
# Dataset creation for COTRATE (run once per robot).
#
# Expected dataset layout (<ROOT>):
#   images/<terrain>_<bag>/<camera>/<timestamp>.png      camera images (camera: left (Spot) / cam1Right (Husky))
#   motion_data/<terrain>_<bag>_odom.csv                 odometry with the traversability score column $SCORE
#   camera_info_<camera>.yaml                            intrinsics, footprint and camera pose of the robot
#   sem_label/<sequence>/<camera>/<timestamp>_gtFine_labelIds.png, label_colors.txt   (test sequences only)
#
# The score column is created beforehand with score_clustering/run_spot.sh / run_husky.sh.
# Needs the DINOv3 code and weights (see README), a GPU is only used by step 2.

ROBOT=spot                                   # spot | husky
ROOT=/path/to/trav_data/spot                # Husky: /path/to/trav_data/husky
SCORE=${SCORE:-cl_traversability}      # column of the odometry csv written by score_clustering
FOOTPRINT=masks_footprint_scores                    # output folder of step 1
SEGMENTS=masks_dinov3_segments                   # output folder of step 2

# 1. Project the robot footprints (with their score) into the images -> $ROOT/$FOOTPRINT/<terrain>/<camera>/<timestamp>.pt
python utils/data/footprint_generation.py --robot $ROBOT --root_path $ROOT --traversability_type $SCORE \
    --footprint_masks_folder $FOOTPRINT

# 2. DINOv3 segment masks seeded at the footprint pixels -> $ROOT/$SEGMENTS/...png
CUDA_VISIBLE_DEVICES=0 python utils/data/mask_generation.py --root_path $ROOT \
    --visual_masks_folder $SEGMENTS --footprint_masks_folder $FOOTPRINT

# 3. Splits: incremental (ImageSets/inc0 ... inc8) and joined (ImageSets/all)
python utils/data/split_data_incremental.py --robot $ROBOT --root_path $ROOT --footprint_masks_folder $FOOTPRINT --mode incremental
python utils/data/split_data_incremental.py --robot $ROBOT --root_path $ROOT --footprint_masks_folder $FOOTPRINT --mode joined
