import os
from pathlib import Path

from paforcing3.config import ROOT

import numpy as np
import torch
import torch.nn.functional as F


def cached_lpips(device):
    home = Path(os.environ.get("TORCH_HOME", ROOT + "/cache/torch"))
    if not (home / "hub/checkpoints/alexnet-owt-7be5be79.pth").is_file():
        return None, "Cached AlexNet absent; LPIPS omitted (no download)"
    os.environ["TORCH_HOME"] = str(home)
    try:
        import lpips

        return lpips.LPIPS(net="alex", pretrained=True, verbose=False).eval().to(device), None
    except Exception as exc:
        return None, f"LPIPS omitted: {type(exc).__name__}: {exc}"


@torch.no_grad()
def score_rgb(gt, pred, device="cpu", lpips=None):
    """Per-frame PSNR and skimage-compatible uniform 7x7 sample-covariance SSIM."""
    if gt.shape != pred.shape or gt.ndim != 4 or gt.shape[-1] != 3 or not len(gt):
        raise ValueError("Expected matching nonempty [T,H,W,3] RGB")
    psnr, ssim, perceptual = [], [], []
    for start in range(0, len(gt), 8):
        a = torch.from_numpy(np.ascontiguousarray(gt[start : start + 8])).to(device).permute(0, 3, 1, 2).float() / 255
        b = torch.from_numpy(np.ascontiguousarray(pred[start : start + 8])).to(device).permute(0, 3, 1, 2).float() / 255
        error = (a - b).square().mean((1, 2, 3)).clamp_min(1e-12)
        psnr.extend((-10 * error.log10()).cpu().tolist())
        a, b = a.double(), b.double()
        ma, mb = F.avg_pool2d(a, 7, 1), F.avg_pool2d(b, 7, 1)
        va = (F.avg_pool2d(a * a, 7, 1) - ma * ma) * (49 / 48)
        vb = (F.avg_pool2d(b * b, 7, 1) - mb * mb) * (49 / 48)
        covariance = (F.avg_pool2d(a * b, 7, 1) - ma * mb) * (49 / 48)
        similarity = ((2 * ma * mb + 0.01**2) * (2 * covariance + 0.03**2)) / (
            (ma * ma + mb * mb + 0.01**2) * (va + vb + 0.03**2)
        )
        ssim.extend(similarity.mean((1, 2, 3)).cpu().tolist())
        if lpips is not None:
            perceptual.extend(lpips(2 * b.float() - 1, 2 * a.float() - 1).reshape(-1).cpu().tolist())
    result = {
        "psnr_db": float(np.mean(psnr)),
        "ssim": float(np.mean(ssim)),
        "lpips": float(np.mean(perceptual)) if perceptual else None,
        "frame_psnr_db": psnr,
        "frame_ssim": ssim,
    }
    if perceptual:
        result["frame_lpips"] = perceptual
    return result
