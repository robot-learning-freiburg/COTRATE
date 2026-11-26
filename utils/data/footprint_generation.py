"""Projects the robot footprints into the camera images and stores the traversability score of every
pixel the robot walked over (one <timestamp>.pt file per image in <root_path>/<footprint_masks_folder>).

The score of each pose is read from the column `--traversability_type` of the odometry csv
(e.g. cl_traversability written by score_clustering/). The projection follows the label generation of
Wild Visual Navigation (Frey et al., ETH Zurich, MIT license).
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation as R, Slerp

from label_creation.image_projector import ImageProjector
from label_creation.nodes import MissionNode, SupervisionNode
from label_creation.traversability_estimator import TraversabilityEstimator

# folders that are only used for evaluation
SKIP_FOLDERS = ("eval", "transition", "asphaltv_", "stairs", "ramp")


def get_pose(df, ts, R_x_h, round=False):
    """Pose (4x4, base in world) of the odometry at timestamp `ts`. With round=True the pose is interpolated
    (linear position, slerp rotation) between the two neighbouring odometry rows."""
    org_ts = True

    if round:
        before = df[df['timestamp'] <= ts].tail(1)
        after = df[df['timestamp'] > ts].head(1)

        if before.empty and after.empty:
            print("Timestamp is out of bounds for interpolation.")
        elif before.empty:
            ts = after['timestamp'].values[0]
        elif after.empty:
            ts = before['timestamp'].values[0]
        else:
            org_ts = False
            t0 = before['timestamp'].values[0]
            t1 = after['timestamp'].values[0]
            alpha = (ts - t0) / (t1 - t0)

            pos0 = before[["position_x", "position_y", "position_z"]].values[0]
            pos1 = after[["position_x", "position_y", "position_z"]].values[0]
            interp_pos = (1 - alpha) * pos0 + alpha * pos1

            q0 = before[["orientation_x", "orientation_y", "orientation_z", "orientation_w"]].values[0]
            q1 = after[["orientation_x", "orientation_y", "orientation_z", "orientation_w"]].values[0]
            slerp = Slerp([t0, t1], R.from_quat([q0, q1]))
            interp_quat = slerp(ts).as_quat()  # [x, y, z, w]

            position_x, position_y, position_z = interp_pos
            orientation_x, orientation_y, orientation_z, orientation_w = interp_quat

    if org_ts:
        position_x = df.loc[df['timestamp'] == ts, 'position_x'].item()
        position_y = df.loc[df['timestamp'] == ts, 'position_y'].item()
        position_z = df.loc[df['timestamp'] == ts, 'position_z'].item()

        orientation_x = df.loc[df['timestamp'] == ts, 'orientation_x'].item()
        orientation_y = df.loc[df['timestamp'] == ts, 'orientation_y'].item()
        orientation_z = df.loc[df['timestamp'] == ts, 'orientation_z'].item()
        orientation_w = df.loc[df['timestamp'] == ts, 'orientation_w'].item()

    position = torch.tensor([position_x, position_y, position_z])
    quaternion = [orientation_x, orientation_y, orientation_z, orientation_w]
    rotation_matrix = R.from_quat(quaternion).as_matrix()
    pose_matrix = torch.eye(4)
    pose_matrix[:3, :3] = torch.from_numpy(rotation_matrix)
    pose_matrix[:3, 3] = position

    return pose_matrix @ R_x_h


def invert_transform(T):
    """Inverse of a rigid 4x4 transform."""
    R_inv = T[:3, :3].T
    T_inv = np.eye(4)
    T_inv[:3, :3] = R_inv
    T_inv[:3, 3] = -R_inv @ T[:3, 3]
    return T_inv


def configure_transformations(calib, robot, R_x_h):
    """Camera intrinsics, footprint pose, camera pose (both in the robot base frame) and robot size from the
    camera_info yaml."""
    K_single = torch.eye(4)
    K_single[:3, :3] = torch.tensor(calib['camera_matrix']['data']).reshape(3, 3)
    K = K_single.unsqueeze(0)

    pose_footprint_in_base = torch.tensor(calib['footprint_base_matrix']['data'])
    if robot == "husky":
        pose_footprint_in_base[1, 3] = pose_footprint_in_base[0, 3]
        pose_footprint_in_base[0, 3] = 0
    size = torch.tensor(calib['size']['data'])

    pose_cam_in_base = torch.tensor(calib['camera_base_matrix']['data']).float()
    pose_cam_in_base = pose_cam_in_base @ R_x_h
    pose_cam_in_base = invert_transform(pose_cam_in_base.float())

    return K, pose_footprint_in_base, pose_cam_in_base, size


if __name__ == "__main__":
    device = "cpu"

    parser = argparse.ArgumentParser(description='Project robot footprints into the camera images')
    parser.add_argument('--robot', type=str, default='spot', choices=['spot', 'husky'])
    parser.add_argument('--root_path', type=str, help='The dir path of the data.')
    parser.add_argument('--traversability_type', type=str, help='Column of the odometry csv holding the score.')
    parser.add_argument('--footprint_masks_folder', type=str, help='Output folder name, e.g. masks_footprint_scores.')
    args = parser.parse_args()

    robot = args.robot
    root_path = args.root_path
    traversability_type = args.traversability_type
    footprint_masks_folder = args.footprint_masks_folder

    R_x_h = torch.eye(4).float()
    if robot == "husky":
        cameras = ["cam1Right"]
        offset = -1e9  # image and odometry timestamps of the husky are offset by one second
        image_size = [768, 1024]
        theta = torch.deg2rad(torch.tensor(-90))
        R_x_h[:3, :3] = torch.tensor([
            [torch.cos(theta), -torch.sin(theta), 0],
            [torch.sin(theta),  torch.cos(theta), 0],
            [0,                 0,                1]])
    else:
        cameras = ["left"]
        offset = 0
        image_size = [1080, 1920]

    images_path = f"{root_path}/images"

    for folder in os.listdir(images_path):
        if any(s in folder for s in SKIP_FOLDERS):
            continue
        print(f"__________________started {folder}___________________")
        images_folder = f"{images_path}/{folder}"
        imu_path = f"{images_folder.replace('images', 'motion_data')}_odom.csv"
        if not os.path.isfile(imu_path):
            print("IMU path does not exist", imu_path)
            continue
        df = pd.read_csv(imu_path)
        df = df.dropna(subset=['timestamp'])
        df['timestamp'] = (df["timestamp"]).astype(int)

        if traversability_type not in df.columns or (df[traversability_type] == -1).all():
            print(f"Traversability type {traversability_type} not found in CSV columns.")
            continue
        for id in cameras:
            image_camera_path = f"{images_path}/{folder}/{id}"
            save_path = image_camera_path.replace("images", footprint_masks_folder)
            if os.path.exists(save_path):
                print(f"Save path {save_path} already exists. Skipping...")
                continue
            os.makedirs(save_path, exist_ok=True)

            with open(f"{root_path}/camera_info_{id}.yaml", 'r') as f:
                calib = yaml.unsafe_load(f)
            K, pose_footprint_in_base, pose_cam_in_base, size = configure_transformations(calib, robot, R_x_h)

            image_projector = ImageProjector(K=K, h=torch.tensor(image_size[0]), w=torch.tensor(image_size[1]))

            all_files = os.listdir(image_camera_path)
            timestamps_images = [int(os.path.splitext(f)[0])  # nanoseconds
                                 for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            timestamps_poses = [ts for ts in list(df["timestamp"].values)]
            timestamps = timestamps_images + timestamps_poses
            timestamps.sort()

            trav = TraversabilityEstimator(
                device=device,
                max_distance=7.0,  # footprints are projected into images up to 7 m away
                image_distance_thr=0.1,
                supervision_distance_thr=0.3,
                extraction_store_folder=save_path)

            counter_pose = 0
            counter_image = 0
            for ts in timestamps:

                if ts in df['timestamp'].values:

                    pose_matrix = get_pose(df, ts, R_x_h, round=False)

                    traversability = torch.FloatTensor([df.loc[df['timestamp'] == ts, traversability_type].values[0]])
                    if traversability == -1:
                        continue

                    counter_pose += 1

                    supervision_node = SupervisionNode(
                        timestamp=ts,
                        pose_base_in_world=pose_matrix,
                        pose_footprint_in_base=pose_footprint_in_base,
                        twist_in_base=torch.eye(4),
                        desired_twist_in_base=torch.eye(4),
                        width=size[0],
                        length=size[1],
                        height=size[2],
                        supervision=torch.FloatTensor([1.0]),
                        traversability=traversability,
                        traversability_var=torch.FloatTensor([1.0]),
                        is_untraversable=False,
                    )

                    trav.add_supervision_node(supervision_node)

                if os.path.isfile(f"{image_camera_path}/{ts}.png"):

                    counter_image += 1

                    image = Image.open(f"{image_camera_path}/{ts}.png").convert("RGB")
                    torch_image = transforms.ToTensor()(image)
                    pose_matrix = get_pose(df, ts + offset, R_x_h, round=True)

                    mission_node = MissionNode(
                        timestamp=ts,
                        pose_base_in_world=pose_matrix,
                        pose_cam_in_base=pose_cam_in_base,
                        image=torch_image,
                        image_projector=image_projector,
                        camera_name="cam1",
                        use_for_training=True,
                    )

                    trav.add_mission_node(mission_node)

            print("pose", counter_pose, "img", counter_image)
            print("supervision node outcomes:", trav._reject_counts)
        print(f"___________________finished {folder}___________________")
