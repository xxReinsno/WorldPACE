"""Pack independent RGB/action episodes for the native Track 1 readers."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from paforcing3.config import ROOT
from paforcing3.evaluate import write_video


def pack(index, destination):
    rows = json.loads(index.read_text(encoding="utf8"))
    seen = set()
    episodes = {"official": [], "qgf": []}
    actions = []
    training = []
    offset = 0
    for row in rows:
        source, split, uid = row["source"], row["split"], row["id"]
        if source not in episodes or split not in ("train", "val", "test"):
            raise ValueError("Unknown source or split")
        if not isinstance(uid, int) or uid < 0 or (source, uid) in seen:
            raise ValueError("Episode ids must be unique nonnegative integers per source")
        seen.add((source, uid))
        path = (index.parent / row["file"]).resolve()
        with np.load(path, allow_pickle=False) as data:
            rgb = data["rgb"]
            act = data["actions"].astype(np.float32)
        n = len(rgb)
        if n < 23 or rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected at least 23 uint8 RGB frames in {path}")
        if act.shape != (n-1, 14) or not np.isfinite(act).all():
            raise ValueError(f"Invalid absolute joint targets in {path}")
        folder = destination / source
        folder.mkdir(exist_ok=True)
        ep = dict(episode_id=uid, task=row["task"], split=split, source=source)
        if source == "official":
            if rgb.shape[1:3] != (480, 640):
                raise ValueError("Official clips require 480 x 640 RGB")
            name = f"{uid}.mp4"
            write_video(folder / name, rgb)
            ep.update(length=n, data_start=offset, data_stop=offset+n,
                      cameras={"cam_high": dict(path=name, start_frame=0)})
            actions.extend([act, act[-1:]])
            offset += n
            if split == "train":
                training.append(act)
        else:
            if rgb.shape[1:3] != (240, 320) or type(row["success"]) is not bool:
                raise ValueError("QGF requires 240 x 320 RGB and boolean success")
            name = f"{uid}.h5"
            with h5py.File(folder / name, "w") as f:
                f["observations/head_rgb"] = rgb
                f["actions/executed"] = act
            ep.update(trajectory=name, action_count=n-1, seed=int(row["seed"]),
                      guidance_weight=float(row["weight"]), success=row["success"],
                      instruction=row["task"])
        episodes[source].append(ep)
    for source, required in [("official", {"train","val","test"}), ("qgf", {"train","val"})]:
        if not required.issubset({e["split"] for e in episodes[source]}):
            raise ValueError(f"Missing {source} splits, expected {required}")
    np.save(destination / "official/actions.npy", np.concatenate(actions))
    low, high = np.quantile(np.concatenate(training), [.01,.99], axis=0)
    for source, group in episodes.items():
        info = dict(fps=15, episodes=group)
        if source == "official":
            info.update(format="robotwin_v3_cosmos_v1", camera="cam_high",
                        action_semantics="absolute_14d_joint; action[t] -> frame[t+1]",
                        action_q01=low.tolist(), action_q99=high.tolist())
        else:
            info.update(format="robotwin_track1_qgf_cosmos_v1", camera="observations/head_rgb")
        info["root"] = str(Path(ROOT) / "datasets" / source)
        (destination / source / "manifest.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    index = parser.parse_args().index
    target = Path(ROOT) / "datasets"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Choose a fresh WORLDPACE_HOME. Found {target}")
    with TemporaryDirectory(dir=target.parent) as scratch:
        stage = Path(scratch) / "datasets"
        stage.mkdir()
        pack(index, stage)
        stage.rename(target)
