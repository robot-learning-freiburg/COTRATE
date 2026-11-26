#
# Copyright (c) 2022-2024, ETH Zurich, Jonas Frey, Matias Mattamala.
# All rights reserved. Licensed under the MIT license.
# See LICENSE file in the project root for details.
#
# Reduced to the label-extraction mode of the Wild Visual Navigation traversability estimator:
# robot footprints (with their traversability score) are projected into the camera images and stored.
import os

import torch

from label_creation.graphs import DistanceWindowGraph, MaxElementsGraph
from label_creation.image_projector import ImageProjector
from label_creation.nodes import MissionNode, SupervisionNode


class TraversabilityEstimator:
    def __init__(self, device: str, max_distance: float, image_distance_thr: float, supervision_distance_thr: float,
                 extraction_store_folder: str):
        """Keeps a graph of supervision nodes (robot poses with score) and of mission nodes (camera images)
        and writes the projected footprint score mask of every image to `extraction_store_folder`."""
        self._device = device
        self._extraction_store_folder = extraction_store_folder

        # Local graph of the robot poses and graph of the images (at most 100 images are kept in memory)
        self._supervision_graph = DistanceWindowGraph(max_distance=max_distance, edge_distance=supervision_distance_thr)
        self._mission_graph = MaxElementsGraph(edge_distance=image_distance_thr, max_elements=100)

        # Counters that show why a supervision node was not used
        self._reject_counts = {
            "invalid_pnode": 0,
            "graph_add_failed": 0,
            "no_last_pnode": 0,
            "no_last_mission_node": 0,
            "no_supervision_mask": 0,
            "no_mission_nodes_in_range": 0,
            "saved": 0,
        }

        torch.set_grad_enabled(True)

    def add_mission_node(self, node: MissionNode):
        """Adds an image to the mission graph and gives it an empty supervision mask."""
        success = self._mission_graph.add_node(node)

        if success and node.use_for_training:
            h, w = node._image.shape[1], node._image.shape[2]
            supervision_mask = torch.ones((1, h, w)).to(self._device) * torch.nan

            node.supervision_mask = supervision_mask
            node.update_supervision_signal()

            return True

        return False

    @torch.no_grad()
    def add_supervision_node(self, pnode: SupervisionNode):
        """Adds a robot pose with its score. The footprint between this and the previous pose is projected
        into all images within range, their masks are updated and stored as <timestamp>.pt
        (channel 0: footprint, channel 1: robot position only)."""
        # If the node is not valid, we do nothing
        if not pnode.is_valid():
            self._reject_counts["invalid_pnode"] += 1
            return False

        # Get last added supervision node
        last_pnode = self._supervision_graph.get_last_node()
        success = self._supervision_graph.add_node(pnode)

        if not success:
            # Update traversability of latest node
            if last_pnode is not None:
                last_pnode.update_traversability(pnode.traversability, pnode.traversability_var)
            self._reject_counts["graph_add_failed"] += 1
            return False

        # If the previous node doesn't exist or it's invalid, we do nothing
        if last_pnode is None or not last_pnode.is_valid():
            self._reject_counts["no_last_pnode"] += 1
            return False

        # Update footprint
        footprint = pnode.make_footprint_with_node(last_pnode)[None]
        pose = pnode._pose_footprint_in_world

        # Get last mission node
        last_mission_node = self._mission_graph.get_last_node()
        if last_mission_node is None:
            self._reject_counts["no_last_mission_node"] += 1
            return False
        if (not hasattr(last_mission_node, "supervision_mask")) or (last_mission_node.supervision_mask is None):
            self._reject_counts["no_supervision_mask"] += 1
            return False

        # Get all mission nodes within a range
        mission_nodes = self._mission_graph.get_nodes_within_radius_range(
            last_mission_node, 0, self._supervision_graph.max_distance
        )

        if len(mission_nodes) < 1:
            self._reject_counts["no_mission_nodes_in_range"] += 1
            return False

        color = torch.ones((1,), device=self._device)

        # Prepare batches
        B = len(mission_nodes)
        K = torch.eye(4, device=self._device).repeat(B, 1, 1)
        supervision_masks = torch.zeros(last_mission_node.supervision_mask.shape, device=self._device).repeat(B, 1, 1, 1)
        pose_masks = torch.full(last_mission_node.supervision_mask.shape, float('nan'), device=self._device).repeat(B, 1, 1, 1)
        pose_camera_in_world = torch.eye(4, device=self._device).repeat(B, 1, 1)
        H = last_mission_node.image_projector.camera.height
        W = last_mission_node.image_projector.camera.width
        footprints = footprint.repeat(B, 1, 1)

        for i, mnode in enumerate(mission_nodes):
            K[i] = mnode.image_projector.camera.intrinsics
            pose_camera_in_world[i] = mnode.pose_cam_in_world

            if not ((not hasattr(mnode, "supervision_mask")) or (mnode.supervision_mask is None)):
                supervision_masks[i] = mnode.supervision_mask

            if not ((not hasattr(mnode, "pose_mask")) or (mnode.supervision_mask is None)):
                pose_masks[i] = mnode.pose_mask

        im = ImageProjector(K, H, W)
        mask, _, _, _ = im.project_and_render(pose_camera_in_world, footprints, color)
        pose_only, valids, _ = im.project(pose_camera_in_world, pose[:3, 3].repeat(B, 1, 1))

        # Pixel of the robot position itself
        pose_only_mask = torch.full_like(mask, float('nan'))
        for i, (footprint_pose, valid) in enumerate(zip(pose_only, valids)):
            if valid:
                pose_only_mask[i, :, footprint_pose.int()[0, 1], footprint_pose.int()[0, 0]] = pnode.traversability
        pose_masks = torch.fmin(pose_masks, pose_only_mask)

        mask = mask * pnode.traversability.to(mask.device)
        supervision_masks = torch.fmin(supervision_masks, mask)

        # Update the masks of all images and store them
        for i, mnode in enumerate(mission_nodes):
            mnode.supervision_mask = supervision_masks[i]
            mnode.pose_mask = pose_masks[i]
            mnode.update_supervision_signal()

            p = os.path.join(self._extraction_store_folder, str(mnode.timestamp).replace(".", "_") + ".pt")
            store = torch.stack((mnode.supervision_mask.nanmean(axis=0), mnode.pose_mask.nanmean(axis=0)))
            torch.save(store, p)
            self._reject_counts["saved"] += 1

        return True
