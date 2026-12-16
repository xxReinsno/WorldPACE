"""Track 1 QGF trajectories stored as HDF5 camera frames and 14-D actions."""

import json
import time
from pathlib import Path

from paforcing3.config import ROOT

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class RoboTwinTrack1QGFDataset(Dataset):
    """Episode-disjoint QGF clips at Track 1's 640x480, 4:3 resolution.

    QGF rollout observations are read losslessly from HDF5 (`head_rgb`) rather
    than decoding the accompanying preview MP4. Action normalization is fitted
    on the official RoboTwin training manifest and shared with the Track 1 SFT.
    """

    def __init__(
        self,
        manifest_path: str = (ROOT + "/datasets/qgf/manifest.json"),
        normalization_manifest_path: str = ROOT + "/datasets/official/manifest.json",
        split: str = "train",
        include_forcing_history: bool = True,
        stride: int = 4,
        image_height: int = 480,
        image_width: int = 640,
    ):
        self.manifest_path = Path(manifest_path)
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get("format") != "robotwin_track1_qgf_cosmos_v1":
            raise ValueError(f"Unsupported Track 1 QGF manifest: {manifest.get('format')!r}")
        if manifest.get("fps") != 15 or manifest.get("camera") != "observations/head_rgb":
            raise ValueError("Track 1 QGF must use 15-FPS head-camera observations")
        if split not in ("train", "val") or stride < 1:
            raise ValueError("Invalid QGF split or clip stride")

        self.root = Path(manifest["root"])
        self.fps = int(manifest["fps"])
        self.include_forcing_history = include_forcing_history
        self.image_height = int(image_height)
        self.image_width = int(image_width)

        official = json.loads(Path(normalization_manifest_path).read_text())
        if official.get("action_semantics") != "absolute_14d_joint; action[t] -> frame[t+1]":
            raise ValueError("Official Track 1 action semantics are incompatible with QGF")
        q01 = np.asarray(official["action_q01"], dtype=np.float32)
        q99 = np.asarray(official["action_q99"], dtype=np.float32)
        if q01.shape != (14,) or q99.shape != (14,):
            raise ValueError("Expected official 14-D action normalization")
        self.action_center = (q01 + q99) / 2
        self.action_half_range = np.maximum((q99 - q01) / 2, 1e-6)

        self.episodes = [ep for ep in manifest["episodes"] if ep["split"] == split]
        if not self.episodes:
            raise ValueError(f"No {split} episodes in {self.manifest_path}")
        self.samples = []
        first = 10 if include_forcing_history else 0
        for ep_index, ep in enumerate(self.episodes):
            # Twelve transitions align one 13-frame action-conditioned clip.
            for start in range(first, int(ep["action_count"]) - 11, stride):
                self.samples.append((ep_index, start))
        if not self.samples:
            raise ValueError(f"No Track 1 QGF clips for split={split}")

    def __len__(self):
        return len(self.samples)

    def _read_rgb_and_actions(self, ep, start, history_start=None):
        path = self.root / ep["trajectory"]
        for attempt in range(5):
            try:
                with h5py.File(path, "r", locking=False) as trajectory:
                    actions = trajectory["actions/executed"]
                    rgb = trajectory["observations/head_rgb"]
                    if actions.shape != (int(ep["action_count"]), 14):
                        raise ValueError(f"Unexpected 14-D actions in {ep['episode_id']}")
                    if rgb.shape != (int(ep["action_count"]) + 1, 240, 320, 3):
                        raise ValueError(f"Unexpected Track 1 camera shape in {ep['episode_id']}: {rgb.shape}")
                    target_rgb = np.asarray(rgb[start : start + 13]).copy()
                    target_action = np.asarray(actions[start : start + 12]).copy()
                    history_rgb = history_action = None
                    if history_start is not None:
                        history_rgb = np.asarray(rgb[history_start : history_start + 13]).copy()
                        history_action = np.asarray(actions[history_start : history_start + 12]).copy()
                    if target_rgb.shape[0] != 13 or target_action.shape != (12, 14):
                        raise ValueError(f"Incomplete target chunk in {ep['episode_id']}")
                    if history_start is not None and (history_rgb.shape[0] != 13 or history_action.shape != (12, 14)):
                        raise ValueError(f"Incomplete forcing history in {ep['episode_id']}")
                    return target_rgb, target_action, history_rgb, history_action
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(min(0.5 * 2**attempt, 4.0))
        raise RuntimeError(f"Could not read QGF episode {path}")

    def _resize(self, rgb: np.ndarray) -> torch.Tensor:
        # Return [C,T,H,W] uint8, matching the native Track 1 SFT loader.
        frames = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float()
        if self.image_height != 240 or self.image_width != 320:
            frames = F.interpolate(
                frames,
                size=(self.image_height, self.image_width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return frames.round().clamp_(0, 255).to(torch.uint8).permute(1, 0, 2, 3).contiguous()

    def _normalize_action(self, action: np.ndarray) -> torch.Tensor:
        normalized = (action - self.action_center) / self.action_half_range
        return torch.from_numpy(np.clip(normalized, -1, 1).astype(np.float32, copy=False))

    def __getitem__(self, index):
        ep_index, start = self.samples[index]
        ep = self.episodes[ep_index]
        gap = 2 + (int(ep["seed"]) * 9973 + start * 37 + 7) % 9 if self.include_forcing_history else 0
        history_start = start - gap if self.include_forcing_history else None
        rgb, action, history_rgb, history_action = self._read_rgb_and_actions(ep, start, history_start)
        video = self._resize(rgb)
        item = {
            "video": video,
            "action": self._normalize_action(action),
            "__key__": f"{ep['episode_id']}:{start}",
            "episode_id": ep["episode_id"],
            "source": "robotwin_qgf",
            "task_name": ep["task"],
            "qgf_weight": float(ep["guidance_weight"]),
            "qgf_success": bool(ep["success"]),
            "ai_caption": ep["instruction"],
            "fps": self.fps,
            "image_size": torch.tensor(
                [self.image_height, self.image_width, self.image_height, self.image_width], dtype=torch.float32
            ),
            "num_frames": 13,
            "padding_mask": torch.zeros(1, self.image_height, self.image_width),
        }
        if self.include_forcing_history:
            item["forcing_video"] = self._resize(history_rgb)
            item["forcing_action"] = self._normalize_action(history_action)
            item["forcing_gap"] = gap
        return item
