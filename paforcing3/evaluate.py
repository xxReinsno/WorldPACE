"""Full episodes with generated history; native DCP/EMA weights, no training teacher."""

import argparse
import json
import os
import time
from pathlib import Path

import av
import h5py
import numpy as np
import torch

from paforcing3.config import Config
from paforcing3.data.loader import make_batch
from paforcing3.data.official import RoboTwinV3Dataset, decode_frames
from paforcing3.data.track1 import RoboTwinTrack1QGFDataset


def write_video(path, rgb, fps=15):
    temporary = path.with_name('.'+path.stem+f'.{os.getpid()}.partial.mp4')
    with av.open(str(temporary), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = rgb.shape[2], rgb.shape[1]
        stream.pix_fmt = "yuv420p"
        for frame in rgb:
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    os.replace(temporary, path)


def inference_config(run):
    import attrs
    from cosmos_framework.configs.base.defaults.compile import CompileConfig
    from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
    from cosmos_framework.inference.common.config import deserialize_config_dict
    from cosmos_framework.inference.model import Cosmos3OmniConfig

    saved = deserialize_config_dict(run / "inference-model.json")
    model_config = Cosmos3OmniConfig(model=saved)
    model_config.parallelism = attrs.asdict(
        ParallelismConfig(
            data_parallel_shard_degree=1,
            data_parallel_replicate_degree=1,
            context_parallel_shard_degree=1,
            enable_inference_mode=True,
        )
    )
    model_config.compile = attrs.asdict(CompileConfig(enabled=False))
    return model_config


def load_model(run, checkpoint):
    from cosmos_framework.inference.common.init import init_script

    init_script(training=False)
    import torch.distributed.checkpoint as dcp
    from cosmos_framework.inference.model import Cosmos3OmniModel
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    model_config = inference_config(run)
    model = Cosmos3OmniModel(model_config).model
    state = {"net_ema." + key: value for key, value in get_model_state_dict(model.net).items()}
    reader = FileSystemReader(str(checkpoint / "model"))
    metadata = reader.read_metadata()
    missing = set(state) - set(metadata.state_dict_metadata)
    if missing:
        raise ValueError(f"EMA checkpoint missing parameters: {sorted(missing)[:10]}")
    dcp.load(state_dict=state, storage_reader=reader, no_dist=True)
    model.eval()
    return model


@torch.no_grad()
def rollout(model, initial, actions, cfg, steps=35, seed=7):
    """API deliberately accepts no future RGB; handles the last partial window."""
    if initial.shape[1] not in (1, 5) or len(actions) + 1 < initial.shape[1]:
        raise ValueError("Expected one or five initial frames and complete actions")
    context = initial
    output = [initial.cpu()]
    cursor, chunk = initial.shape[1] - 1, 0
    while cursor < len(actions):
        history = context.shape[1]
        count = min(13 - history, len(actions) - cursor)
        window = torch.zeros(3, 13, cfg.height, cfg.width, dtype=torch.uint8, device=context.device)
        window[:, :history] = context
        lo = cursor - history + 1
        current = torch.as_tensor(actions[lo : cursor + 13 - history], device=context.device, dtype=torch.float32)
        if len(current) < 12:
            current = torch.cat([current, current[-1:].repeat(12 - len(current), 1)])
        item = {"video": window, "action": current, "source": "evaluation", "__key__": str(chunk)}
        batch = make_batch([item], cfg)
        sampling = model._sampling_batch(batch, [window], [current], history)
        device_type = context.device.type
        with torch.autocast(device_type, enabled=device_type == "cuda", dtype=torch.bfloat16, cache_enabled=False):
            result = model.generate_samples_from_batch(
                sampling, net=model.net, guidance=1.0, seed=[seed + chunk], num_steps=steps
            )
            pred = ((model.decode(result["vision"][0]).float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[0]
        future = pred[:, history : history + count]
        output.append(future.cpu())
        context = torch.cat([context, future.to(context.device)], dim=1)[:, -5:]
        cursor += count
        chunk += 1
        print(json.dumps(dict(event='rollout_progress', windows=chunk, actions_done=cursor,
                              actions_total=len(actions))), flush=True)
    return torch.cat(output, dim=1).permute(1, 2, 3, 0).cpu().numpy(), chunk


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", choices=["official", "qgf", "worldarena"], default="official")
    parser.add_argument("--worldarena-inputs", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit", type=int)
    parser.add_argument('--episode-list', type=Path)
    parser.add_argument('--video-fps', type=int, default=15)
    args = parser.parse_args()
    if not 0 <= args.rank < args.world_size or args.steps < 1:
        raise ValueError("Invalid evaluation shard/sampler")
    cfg = Config.load(args.run_dir / "paforcing.json")
    model = load_model(args.run_dir, args.checkpoint)
    step = int(args.checkpoint.name.split("_")[-1])
    if args.source in ("official", "worldarena"):
        child = RoboTwinV3Dataset(cfg.official_manifest, split="test", image_height=cfg.height, image_width=cfg.width)
    else:
        child = RoboTwinTrack1QGFDataset(
            cfg.qgf_manifest, cfg.official_manifest, split="val", image_height=cfg.height, image_width=cfg.width
        )
    episodes = child.episodes
    if args.source == "worldarena":
        if not args.worldarena_inputs:
            raise ValueError("WorldArena requires initial image/action input JSON")
        episodes = json.loads(args.worldarena_inputs.read_text())
    if args.episode_list:
        selected = json.loads(args.episode_list.read_text())
        lookup = {str(ep['episode_id']): ep for ep in episodes}
        if len(selected) != len(set(selected)) or any(str(k) not in lookup for k in selected):
            raise ValueError('Invalid paired episode list')
        episodes = [lookup[str(k)] for k in selected]
    episodes = episodes[: args.limit] if args.limit else episodes
    args.output.mkdir(parents=True, exist_ok=True)
    from paforcing3.quality import cached_lpips, score_rgb

    perceptual, note = cached_lpips("cuda") if args.source != "worldarena" else (None, None)
    records = []
    for index, ep in enumerate(episodes):
        if index % args.world_size != args.rank:
            continue
        name = str(ep["episode_id"])
        if name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("Unsafe episode identifier")
        record_file = args.output / f"{name}.json"
        if record_file.exists():
            record = json.loads(record_file.read_text())
            expected = (str(args.checkpoint), args.steps, args.seed + index * 100003, cfg.setting)
            actual = (record["checkpoint"], record["sampling_steps"], record["seed"], record["setting"])
            if actual != expected or not record["ema"] or not (args.output / f"{name}.mp4").is_file():
                raise ValueError("Existing evaluation output is incompatible or incomplete")
            if args.source != "worldarena" and not (args.output / f"{name}_gt.mp4").is_file():
                raise ValueError("Existing GT output is missing")
            if record.get('source') != args.source or record.get('video_fps',15) != args.video_fps:
                raise ValueError('Existing source/video time protocol differs')
            for suffix in (['.mp4'] if args.source == 'worldarena' else ['.mp4','_gt.mp4']):
                with av.open(str(args.output/(name+suffix))) as container:
                    stream = container.streams.video[0]
                    if (stream.width,stream.height) != (cfg.width,cfg.height) or float(stream.average_rate) != args.video_fps:
                        raise ValueError('Existing video format differs')
                    if sum(1 for _ in container.decode(video=0)) != record['frames']:
                        raise ValueError('Existing video is truncated')
            records.append(record)
            continue
        for orphan in (args.output / f"{name}.mp4", args.output / f"{name}_gt.mp4"):
            if orphan.exists():
                archive = args.output / "partial"
                archive.mkdir(exist_ok=True)
                orphan.rename(archive / f"{time.time_ns()}_{orphan.name}")
        if args.source == "official":
            cam = ep["cameras"][child.camera]
            rgb = decode_frames(child.root / cam["path"], cam["start_frame"], ep["length"], 15, cfg.height, cfg.width)
            raw = np.asarray(child.actions[ep["data_start"] : ep["data_stop"] - 1]).copy()
        elif args.source == "qgf":
            with h5py.File(child.root / ep["trajectory"], "r", locking=False) as handle:
                raw = np.asarray(handle["actions/executed"]).copy()
                rgb = child._resize(np.asarray(handle["observations/head_rgb"]).copy())
        else:
            from PIL import Image

            with h5py.File(ep["hdf5"], "r", locking=False) as handle:
                raw = np.asarray(handle["joint_action/vector"], np.float32)[:-1]
            image = np.asarray(Image.open(ep["first_frame"]).convert("RGB").resize((cfg.width, cfg.height))).copy()
            rgb = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(1)
        actions = np.clip((raw - child.action_center) / child.action_half_range, -1, 1).astype(np.float32)
        initial = 1 if args.source == "worldarena" else 5
        start = time.monotonic()
        predicted, windows = rollout(
            model, rgb[:, :initial].to("cuda"), actions, cfg, args.steps, args.seed + index * 100003
        )
        assert len(predicted) == len(actions) + 1
        write_video(args.output / f"{name}.mp4", predicted, args.video_fps)
        record = dict(
            episode_id=name,
            source=args.source,
            split="test" if args.source == "official" else "val" if args.source == "qgf" else "worldarena",
            frames=len(predicted),
            windows=windows,
            seconds=time.monotonic() - start,
            initial_frames=initial,
            checkpoint=str(args.checkpoint),
            checkpoint_training_step=step,
            ema=True,
            sampling_steps=args.steps,
            seed=args.seed + index * 100003,
            setting=cfg.setting,
            model_fps=cfg.fps,
            video_fps=args.video_fps,
        )
        if args.source != "worldarena":
            gt = rgb.permute(1, 2, 3, 0).numpy()
            record.update(score_rgb(gt[initial:], predicted[initial:], "cuda", perceptual))
            record["rgb_mae"] = float(
                np.abs(gt[initial:].astype(np.float32) - predicted[initial:].astype(np.float32)).mean() / 255
            )
            record["lpips_note"] = note
            write_video(args.output / f"{name}_gt.mp4", gt, args.video_fps)
        temporary = args.output/f'.{name}.{os.getpid()}.json.tmp'
        temporary.write_text(json.dumps(record, indent=2)+'\n')
        temporary.replace(args.output/f'{name}.json')
        records.append(record)
        print(json.dumps({key: value for key, value in record.items() if not key.startswith("frame_")}), flush=True)
    temporary = args.output/f'.summary-rank{args.rank}.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(records, indent=2)+'\n')
    temporary.replace(args.output/f'summary-rank{args.rank}.json')


if __name__ == "__main__":
    main()
