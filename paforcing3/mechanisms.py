import random

import torch
import torch.nn.functional as F


def forcing_schedule(step, cfg):
    # Same actual schedule as Ctrl-World: no forcing before warmup, then p=0.4.
    used = (
        cfg.flags[0]
        and step >= cfg.forcing_warmup
        and random.Random(cfg.seed * 1_000_003 + step).random() < cfg.forcing_probability
    )
    steps = random.Random(cfg.seed + step).randint(cfg.forcing_min_steps, cfg.forcing_max_steps)
    return used, steps


def pad_actions(actions, width=64):
    if actions.ndim != 2 or actions.shape != (12, 14) or not torch.isfinite(actions).all():
        raise ValueError("Expected 12 finite absolute 14D action transitions")
    if actions.abs().max() > 1.00001:
        raise ValueError("Actions must use official-train quantile normalization")
    return F.pad(actions.float(), (0, width - 14))


def replace_history(target, generated, gap, threshold=0.25):
    """uint8 [3,13,H,W]: preserve RGB0 and all future, partial overlap at large gaps."""
    if target.shape != generated.shape or target.ndim != 4 or target.shape[:2] != (3, 13) or not 2 <= gap <= 10:
        raise ValueError("Invalid RGB history window")
    count = min(5, 13 - gap)
    candidate = generated[:, gap : gap + count].detach()
    result = target.clone()
    accepted = (candidate.float() - target[:, :count].float()).abs().mean() / 255 <= threshold
    if accepted:
        result[:, 1:count] = candidate[:, 1:count]
    return result.detach(), (count - 1) / 4 if accepted else 0.0


def paired_motion_loss(student, teacher, motion_weight):
    if student.shape != teacher.shape or student.ndim != 5 or student.shape[1] != 2:
        raise ValueError("Expected [B,2,Hpatch,Wpatch,D]")
    student, teacher = student.float(), teacher.detach().float()
    frame = (1 - F.cosine_similarity(student, teacher, dim=-1)).mean()
    ds, dt = student[:, 1] - student[:, 0], teacher[:, 1] - teacher[:, 0]
    with torch.no_grad():
        magnitude = dt.norm(dim=-1)
        relative = magnitude / magnitude.mean((1, 2), keepdim=True).clamp_min(1e-6)
        weight = (0.25 + 0.75 * relative).clamp(max=4)
        weight = weight / weight.mean((1, 2), keepdim=True).clamp_min(1e-6)
    motion = ((1 - F.cosine_similarity(ds, dt, dim=-1, eps=1e-6)) * weight).sum() / weight.sum().clamp_min(1e-6)
    return frame + motion_weight * motion, frame, motion


def feature_pairs(projected, token_shapes, noisy_indexes, pixel_shapes, latent_endpoints=(2, 3)):
    """Unpack ONLY native noisy-patch outputs; select latent endpoints, then resize."""
    pairs, offset = [], 0
    for shape, indexes, (height, width) in zip(token_shapes, noisy_indexes, pixel_shapes):
        _, ph, pw = shape
        indexes = indexes.tolist()
        count = len(indexes) * ph * pw
        tokens = projected[offset : offset + count]
        if len(tokens) != count:
            raise ValueError("Truncated native noisy patch tensor")
        offset += count
        grid = tokens.reshape(len(indexes), ph, pw, -1)
        pair = grid[[indexes.index(frame) for frame in latent_endpoints]].permute(0, 3, 1, 2)
        pair = F.interpolate(pair.float(), (height // 16, width // 16), mode="bilinear", align_corners=False)
        pairs.append(pair.permute(0, 2, 3, 1))
    if offset != len(projected):
        raise ValueError("Native noisy patch count does not match packed metadata")
    return torch.stack(pairs)


def conditioning_pixels(video, history):
    """Remove every future RGB before VAE encoding in sampling."""
    if video.ndim != 4 or video.shape[0] != 3 or history not in (1, 5):
        raise ValueError("Expected [3,T,H,W], history 1 or 5")
    safe = torch.zeros_like(video)
    safe[:, :history] = video[:, :history]
    return safe
