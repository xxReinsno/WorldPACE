import os

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from paforcing3.config import Config
from paforcing3.mechanisms import pad_actions

from .official import RoboTwinV3Dataset
from .track1 import RoboTwinTrack1QGFDataset


class Track1Dataset(Dataset):
    def __init__(self, config, split="train"):
        self.cfg = config.validate()
        common = dict(
            split=split,
            include_forcing_history=config.setting != "official_sft",
            stride=config.stride,
            image_height=config.height,
            image_width=config.width,
        )
        self.official = RoboTwinV3Dataset(config.official_manifest, **common)
        self.qgf = None
        if config.setting != "official_sft":
            self.qgf = RoboTwinTrack1QGFDataset(config.qgf_manifest, config.official_manifest, **common)
            for attr in ("action_center", "action_half_range"):
                if not torch.allclose(
                    torch.as_tensor(getattr(self.official, attr)), torch.as_tensor(getattr(self.qgf, attr))
                ):
                    raise ValueError("Official/QGF action statistics differ")

    def __len__(self):
        return len(self.official) + (len(self.qgf) if self.qgf is not None else 0)

    def __getitem__(self, index):
        source, child = index
        sample = (self.official if source == 0 else self.qgf)[child]
        keys = ["video", "action", "source", "__key__"]
        if self.cfg.setting != "official_sft":
            keys += ["forcing_video", "forcing_action", "forcing_gap"]
        return {key: sample[key] for key in keys}


class SourceSampler(Sampler):
    """Same exact global 1:3 stream and rotating rank assignment as Ctrl-World."""

    def __init__(self, dataset, rank, world, steps, seed=7, start_step=0, batch_size=1):
        self.dataset, self.rank, self.world = dataset, rank, world
        self.steps, self.seed, self.start_step = steps, seed, start_step
        self.batch_size = batch_size
        if not 0 <= rank < world or not 0 <= start_step <= steps or batch_size < 1:
            raise ValueError("Invalid sampler coordinates")
        if dataset.qgf is not None and world * batch_size % 4:
            raise ValueError("Mixed global batch must be divisible by 4")

    def _stream(self, source):
        child = self.dataset.official if source == 0 else self.dataset.qgf
        generator = torch.Generator().manual_seed(self.seed + source * 97409)
        while True:
            yield from torch.randperm(len(child), generator=generator).tolist()

    def __len__(self):
        return (self.steps - self.start_step) * self.batch_size

    def __iter__(self):
        streams = [self._stream(0), self._stream(1) if self.dataset.qgf is not None else None]
        for step in range(self.steps):
            for slot in range(self.world * self.batch_size):
                source = 0 if self.dataset.qgf is None or (step * self.world * self.batch_size + slot) % 4 == 0 else 1
                child = next(streams[source])
                if step >= self.start_step and (slot // self.batch_size + step) % self.world == self.rank:
                    yield source, child


def make_batch(items, cfg, plan_factory=None):
    if plan_factory is None:
        from cosmos_framework.data.generator.sequence_packing import SequencePlan

        plan_factory = SequencePlan
    batch = {
        "video": [],
        "action": [],
        "raw_action_dim": [],
        "domain_id": [],
        "image_size": [],
        "ai_caption": [],
        "sequence_plan": [],
        "mode": [],
        "source": [],
        "__key__": [],
    }
    for item in items:
        video = item["video"]
        if video.shape != (3, 13, cfg.height, cfg.width) or video.dtype != torch.uint8:
            raise ValueError("Expected native Track1 uint8 RGB clip")
        batch["video"].append(video.unsqueeze(0))
        batch["action"].append(pad_actions(item["action"], cfg.max_action_dim))
        batch["raw_action_dim"].append(torch.tensor(14))
        batch["domain_id"].append(torch.tensor(cfg.domain_id))
        batch["image_size"].append(torch.tensor([[cfg.height, cfg.width] * 2], dtype=torch.float32))
        batch["ai_caption"].append("")
        batch["mode"].append("forward_dynamics")
        batch["sequence_plan"].append(
            plan_factory(
                has_text=True,
                has_vision=True,
                has_action=True,
                condition_frame_indexes_vision=[0, 1],
                condition_frame_indexes_action=list(range(12)),
                action_start_frame_offset=1,
            )
        )
        for key in ("source", "__key__"):
            batch[key].append(item[key])
        if "forcing_video" in item:
            for key in ("forcing_video", "forcing_action", "forcing_gap"):
                batch.setdefault("_" + key, []).append(item[key])
    batch.update(
        fps=torch.full((len(items),), float(cfg.fps)),
        conditioning_fps=torch.full((len(items),), float(cfg.fps)),
        num_frames=torch.full((len(items),), cfg.frames),
        is_preprocessed=False,
    )
    return batch


class Track1Loader:
    def __init__(self, paforcing, split="train", world=None, rank=None):
        self.cfg = Config(**paforcing).validate()
        self.dataset = Track1Dataset(self.cfg, split)
        self.world = int(os.environ.get("WORLD_SIZE", "1")) if world is None else world
        self.rank = int(os.environ.get("RANK", "0")) if rank is None else rank
        self.start = 0

    def set_start_iteration(self, iteration):
        # Native ImaginaireTrainer calls this AFTER restoring committed DCP iteration.
        self.start = int(iteration)

    def __iter__(self):
        from functools import partial

        sampler = SourceSampler(self.dataset, self.rank, self.world, self.cfg.max_steps, self.cfg.seed, self.start,
                                batch_size=self.cfg.batch_size)
        return iter(
            DataLoader(
                self.dataset,
                batch_size=self.cfg.batch_size,
                sampler=sampler,
                num_workers=self.cfg.workers,
                pin_memory=True,
                collate_fn=partial(make_batch, cfg=self.cfg),
                generator=torch.Generator().manual_seed(self.cfg.seed),
            )
        )

    def __len__(self):
        return self.cfg.max_steps - self.start
