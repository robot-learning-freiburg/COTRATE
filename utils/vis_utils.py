import os
import tempfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from PIL import Image


def overlay_patch_scores(image, patch_scores, alpha=0.6):
    """Blends the rainbow-coloured score map with the image and adds a colour bar.
    Returns the rendered figure as a PIL image (logged to wandb / used for visualisation)."""
    plt.ioff()
    heatmap = cv2.applyColorMap((patch_scores.detach().cpu().numpy() * 255).astype(np.uint8), cv2.COLORMAP_RAINBOW)
    overlay = cv2.addWeighted(heatmap, alpha, image.astype(np.uint8), 1 - alpha, 0)

    fig, ax = plt.subplots()
    ax.imshow(overlay)
    sm = plt.cm.ScalarMappable(cmap='rainbow', norm=colors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical')
    cbar.set_label('Relative Traversability Map (0-1)', rotation=270, labelpad=15)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmpfile:
        plt.savefig(tmpfile.name, format='png', dpi=200)
        tmpfile_path = tmpfile.name
    pil_image = Image.open(tmpfile_path)
    pil_image.load()
    plt.close()
    os.unlink(tmpfile_path)
    return pil_image


def visualize_recon(img, patch_scores, alpha=0.6):
    """Overlays the predicted traversability scores on a batch of (denormalised) images."""
    return [overlay_patch_scores(img[i].permute(1, 2, 0).cpu().numpy(), patch_scores[i], alpha=alpha)
            for i in range(img.shape[0])]
