"""RoboTwin LeRobot v3 clips for the native Cosmos action-conditioned trainer.

AV1 is decoded with PyAV because decord cannot read these MP4 files. Each 13-frame
clip contains 12 absolute 14-D actions: action[t] moves frame[t] to frame[t+1].
"""

import json
import re
from pathlib import Path

from paforcing3.config import ROOT

import av
import numpy as np
import torch
from torch.utils.data import Dataset


def decode_frames(
    path: Path,
    start: int,
    count: int,
    fps: int,
    height: int = 256,
    width: int = 256,
) -> torch.Tensor:
    """Seek to file-local frame indices and fail closed on missing/duplicated frames."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        seek_time = max(0, (start - 2) / fps)
        container.seek(int(seek_time / stream.time_base), stream=stream, backward=True)
        frames = {}
        for frame in container.decode(stream):
            index = round(float(frame.time) * fps)
            if index < start:
                continue
            if index >= start + count:
                break
            if index in frames:
                raise RuntimeError(f"Duplicate frame {index} in {path}")
            frames[index] = torch.from_numpy(frame.reformat(width=width, height=height, format="rgb24").to_ndarray())
        expected = range(start, start + count)
        if any(i not in frames for i in expected):
            raise RuntimeError(f"Missing AV1 frame(s) in {path}: {sorted(set(expected) - frames.keys())}")
        return torch.stack([frames[i] for i in expected]).permute(3, 0, 1, 2).contiguous()


class RoboTwinV3Dataset(Dataset):
    def __init__(
        self,
        manifest_path: str = ROOT + "/datasets/official/manifest.json",
        split: str = "train",
        camera: str = "cam_high",
        include_forcing_history: bool = False,
        stride: int = 4,
        image_height: int = 256,
        image_width: int = 256,
        task_pattern: str | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        manifest = json.loads(self.manifest_path.read_text())
        if manifest["camera"] != camera:
            raise ValueError("Manifest must be rebuilt for the selected camera")
        if manifest["format"] != "robotwin_v3_cosmos_v1":
            raise ValueError("Unknown RoboTwin manifest format")
        if split not in ("train", "val", "test") or stride < 1 or image_height < 1 or image_width < 1:
            raise ValueError("Invalid split or stride")
        self.root = Path(manifest["root"])
        self.fps, self.camera = manifest["fps"], camera
        self.include_forcing_history = include_forcing_history
        self.image_height, self.image_width = image_height, image_width
        self.actions = np.load(self.manifest_path.parent / "actions.npy", mmap_mode="r")
        task_re = re.compile(task_pattern, re.IGNORECASE) if task_pattern else None
        matching_episodes = [ep for ep in manifest["episodes"] if task_re is None or task_re.search(ep["task"])]
        self.episodes = [ep for ep in matching_episodes if ep["split"] == split]
        if not self.episodes:
            raise ValueError(f"No {split} episodes match task_pattern={task_pattern!r}")
        if task_pattern:
            # Fit action normalization only on matching train episodes; validation
            # reuses these same train-only statistics to avoid leakage.
            train_rows = [ep for ep in matching_episodes if ep["split"] == "train"]
            if not train_rows:
                raise ValueError(f"No training episodes match task_pattern={task_pattern!r}")
            train_indices = np.concatenate([np.arange(ep["data_start"], ep["data_stop"] - 1) for ep in train_rows])
            q01, q99 = np.quantile(self.actions[train_indices], [0.01, 0.99], axis=0)
        else:
            q01, q99 = np.array(manifest["action_q01"], np.float32), np.array(manifest["action_q99"], np.float32)
        self.action_center = (q01 + q99) / 2
        self.action_half_range = np.maximum((q99 - q01) / 2, 1e-6)
        self.samples = []
        for ep_index, ep in enumerate(self.episodes):
            # Generated-history offset is deterministically varied in [2,10].
            first = 10 if include_forcing_history else 0
            for start in range(first, ep["length"] - 12, stride):
                self.samples.append((ep_index, start))
        if not self.samples:
            raise ValueError(f"No {split} clips found in {self.manifest_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ep_index, start = self.samples[index]
        ep = self.episodes[ep_index]
        cam = ep["cameras"][self.camera]
        gap = 2 + (ep["episode_id"] * 9973 + start * 37 + 7) % 9 if self.include_forcing_history else 0
        video_start = start - gap
        frames = decode_frames(
            self.root / cam["path"],
            cam["start_frame"] + video_start,
            13 + gap,
            self.fps,
            self.image_height,
            self.image_width,
        )
        lo = ep["data_start"] + start
        raw_action = np.asarray(self.actions[lo : lo + 12]).copy()
        action = torch.from_numpy(np.clip((raw_action - self.action_center) / self.action_half_range, -1, 1))
        data = {
            "video": frames[:, gap:],
            "action": action,
            "__key__": f"{ep['episode_id']}:{start}",
            "episode_id": ep["episode_id"],
            "source": ep["source"],
            "ai_caption": ep["task"],
            # Native 2.5-AC reason-embedding config projects 100352 -> 1024.
            # A single unconditional token avoids downloading its 7B text encoder.
            "fps": self.fps,
            "image_size": torch.tensor(
                [self.image_height, self.image_width, self.image_height, self.image_width], dtype=torch.float32
            ),
            "num_frames": 13,
            "padding_mask": torch.zeros(1, self.image_height, self.image_width),
        }
        if self.include_forcing_history:
            history_action = np.asarray(self.actions[lo - gap : lo - gap + 12]).copy()
            data["forcing_video"] = frames[:, :13]
            data["forcing_action"] = torch.from_numpy(
                np.clip((history_action - self.action_center) / self.action_half_range, -1, 1)
            )
            data["forcing_gap"] = gap
        return data
