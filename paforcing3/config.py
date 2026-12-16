import os
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = str(Path(os.environ.get("WORLDPACE_HOME", Path(__file__).resolve().parents[1] / "workspace")).expanduser().resolve())
FRAMEWORK_COMMIT = "7cfaf7854b2114eda5deb36250a7e8f00c64d69e"
SETTINGS = {
    "official_sft": (False, False, False, False),
    "mix_sft": (False, False, False, False),
    "self_forcing_only": (True, False, False, False),
    "feature_align_only": (False, False, True, True),
    "causal_forcing_only": (True, True, False, False),
    "causal_forcing_feature_align": (True, True, True, False),
    "causal_forcing_motion_feature_align": (True, True, True, True),
    "self_forcing_motion_feature_align": (True, False, True, True),
}


@dataclass
class Config:
    setting: str = "causal_forcing_motion_feature_align"
    track: int = 1
    height: int = 480
    width: int = 640
    frames: int = 13
    history: int = 5
    fps: int = 15
    action_dim: int = 14
    max_action_dim: int = 64
    domain_id: int = 17
    temporal_factor: int = 4
    spatial_factor: int = 16
    patch_size: int = 2
    teacher_dim: int = 768
    dino_frames: tuple = (8, 12)
    dino_path: str = ROOT + "/models/dinov3-vitb16-pretrain-lvd1689m"
    official_manifest: str = ROOT + "/datasets/official/manifest.json"
    qgf_manifest: str = ROOT + "/datasets/qgf/manifest.json"
    seed: int = 7
    forcing_probability: float = 0.4
    forcing_warmup: int = 2000
    forcing_min_steps: int = 1
    forcing_max_steps: int = 5
    reanchor_mae: float = 0.25
    dino_weight: float = 0.1
    motion_weight: float = 0.25
    stride: int = 4
    max_steps: int = 20000
    workers: int = 4
    batch_size: int = int(os.environ.get("COSMOS3_BATCH_SIZE", "4"))

    def __post_init__(self):
        # Hydra supplies sequences as ListConfig; keep the sidecar plain JSON.
        self.dino_frames = tuple(self.dino_frames)

    @property
    def flags(self):
        return SETTINGS[self.setting]

    def validate(self):
        if self.setting not in SETTINGS or self.track != 1:
            raise ValueError("This implementation is Track1 only")
        if (
            self.frames,
            self.history,
            self.fps,
            self.action_dim,
            self.max_action_dim,
            self.domain_id,
            self.temporal_factor,
            self.spatial_factor,
            self.patch_size,
        ) != (13, 5, 15, 14, 64, 17, 4, 16, 2):
            raise ValueError("Incompatible Cosmos3/RoboTwin protocol")
        if self.height % 32 or self.width % 32 or min(self.height, self.width) < 64:
            raise ValueError("Dimensions must support VAE 16x and 2x2 patches")
        if tuple(self.dino_frames) != (8, 12) or self.teacher_dim != 768:
            raise ValueError("Paired RGB endpoints are 8/12; DINOv3 ViT-B width is 768")
        if not 0 <= self.forcing_probability <= 1 or self.forcing_warmup < 0:
            raise ValueError("Invalid forcing schedule")
        if not 1 <= self.forcing_min_steps <= self.forcing_max_steps:
            raise ValueError("Invalid forcing sampler steps")
        if min(self.dino_weight, self.motion_weight, self.reanchor_mae) < 0:
            raise ValueError("Negative loss/reanchor weight")
        if min(self.stride, self.max_steps, self.batch_size) < 1 or self.workers < 0:
            raise ValueError("Invalid loader settings")
        return self

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text())).validate()

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")
