"""Image descriptors shared by the calibration script and the upload interface."""
import random
import numpy as np
import torch
from spai_mini.fft_utils import fft2c, ifft2c
from spai_mini.inference import aggregate_logits_batch
from spai_mini.preprocess import native_crops


def regions(im):
    crops, boxes = native_crops(im, n=16, size=64, rng=random.Random(42),
                               mode="texture", return_boxes=True)
    return np.stack([np.asarray(c) for c in crops]), len(set(boxes))


@torch.inference_mode()
def describe(model, images):
    """Concatenate the four pooled logits, channel means and spatial deviations."""
    n, k = images.shape[:2]
    x = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 255
    logits, moments = [], []
    for net in model.members:
        data = x
        if net.spectral:
            detail = ifft2c(fft2c(x) * net.mask).real
            data = torch.cat((x, (detail * 6).clamp(-1, 1)), dim=1)
        maps = net.cnn.features(data.contiguous(memory_format=torch.channels_last))
        avg = net.cnn.pool(maps).flatten(1)
        scores = net.cnn.classifier(avg).float().reshape(n, k)
        logits.append(aggregate_logits_batch(scores))
        pooled = avg.float().reshape(n, k, -1)
        moments.extend([pooled.mean(1), pooled.std(1, unbiased=False)])
    return torch.cat([torch.stack(logits, dim=1), *moments], dim=1).cpu().numpy()
