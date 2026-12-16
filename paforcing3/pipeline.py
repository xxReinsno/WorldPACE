"""Audited Track1 official base -> full -> paired full-episode evaluation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from paforcing3.config import ROOT, Config
from paforcing3.preflight import audit

REPO = Path(__file__).resolve().parents[1]


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def recipe(setting, name, checkpoint):
    return f'''[job]
task = "vfm"
experiment = "paforcing3_track1_{setting}"
project = "robotwin_cosmos3_paforcing"
group = "track1"
name = "{name}"
wandb_mode = "{os.environ.get('WANDB_MODE', 'disabled')}"

[model]
precision = "bfloat16"

[model.parallelism]
data_parallel_shard_degree = 8
data_parallel_replicate_degree = 1
context_parallel_shard_degree = 1

[model.activation_checkpointing]
mode = "full"

[model.tokenizer]
vae_path = "${{oc.env:WAN_VAE_PATH}}"

[optimizer]
lr = 0.00001

[trainer]
max_iter = 20000
logging_iter = 20

[checkpoint]
load_path = "{checkpoint}"
save_iter = 5000
'''


def prepare(name):
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
        raise ValueError("Use a unique alphanumeric run name")
    root = Path(ROOT + "/results/cosmos3-paforcing") / name
    root.mkdir(parents=True, exist_ok=False)
    out_root = Path(ROOT + "/checkpoints/cosmos3-paforcing")
    stages = []
    initial = os.environ.get("COSMOS3_BASE_DCP", ROOT + "/checkpoints/cosmos3/Cosmos3-Nano")
    for label, setting in [("base", "official_sft"), ("full", "causal_forcing_motion_feature_align")]:
        stage_name = name + "_" + label
        out = out_root / "robotwin_cosmos3_paforcing/track1" / stage_name
        cfg = Config(setting=setting)
        if label == "base":
            cfg.forcing_probability = cfg.dino_weight = cfg.motion_weight = 0.0
        cfg.save(root / f"{label}.json")
        toml = root / f"{label}.toml"
        toml.write_text(recipe(setting, stage_name, str(initial)))
        final = out / "checkpoints/iter_000020000"
        stages.append(
            dict(
                phase=label,
                setting=setting,
                config=str(root / f"{label}.json"),
                recipe=str(toml),
                output=str(out),
                checkpoint=str(final),
                initializer=str(initial),
            )
        )
        initial = final
    manifest = dict(
        name=name,
        created=time.time(),
        track=1,
        gpu_indices=list(range(8)),
        world_size=8,
        global_batch=8 * Config().batch_size,
        stages=stages,
        preflight=audit(),
        code_sha256={
            str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((REPO / "paforcing3").rglob("*.py"))
        },
    )
    write_json(root / "manifest.json", manifest)
    write_json(root / "status.json", {"state": "prepared", "base": "waiting", "full": "waiting", "eval": "waiting"})
    print(json.dumps({"launch_dir": str(root), "preflight": manifest["preflight"]}, indent=2))


def require_idle():
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    records = [tuple(int(value.strip()) for value in line.split(",")) for line in lines]
    if len(records) != 8 or any(memory > 100 or utilization for _, memory, utilization in records):
        raise RuntimeError(f"Track1 requires eight idle GPUs; currently {records}")


def run(folder):
    folder = folder.resolve()
    manifest = json.loads((folder / "manifest.json").read_text())
    if not all(audit()["checks"].values()):
        raise RuntimeError("Native runtime/weights missing; run preflight --require-native first")
    env_batch = Config().batch_size
    if manifest["global_batch"] != env_batch * 8:
        raise ValueError("Use the batch size recorded at preparation")
    expected_root = Path(ROOT) / "results/cosmos3-paforcing" / manifest["name"]
    if folder.resolve() != expected_root.resolve():
        raise ValueError("Use the same WORLDPACE_HOME as during preparation")
    require_idle()
    for relative, expected in manifest["code_sha256"].items():
        if hashlib.sha256((REPO / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Code changed after preparation: {relative}")
    import fcntl

    lock = os.open(folder / "pipeline.lock", os.O_CREAT | os.O_WRONLY, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
        OMP_NUM_THREADS="4",
        PYTHONUNBUFFERED="1",
        IMAGINAIRE_OUTPUT_ROOT=ROOT + "/checkpoints/cosmos3-paforcing",
        WANDB_DIR=str(folder),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    status = {"state": "starting", "base": "waiting", "full": "waiting", "eval": "waiting"}
    try:
        for stage in manifest["stages"]:
            phase = stage["phase"]
            if (Path(stage["checkpoint"]) / "model/.metadata").is_file():
                status[phase] = "completed"
                write_json(folder / "status.json", status)
                continue
            status.update(state=phase + "_running", active_phase=phase)
            status[phase] = "running"
            output = Path(stage["output"])
            output.mkdir(parents=True, exist_ok=True)
            if (output / "paforcing.json").exists():
                if (output / "paforcing.json").read_bytes() != Path(stage["config"]).read_bytes():
                    raise RuntimeError("Refusing incompatible resume config")
            else:
                (output / "paforcing.json").write_bytes(Path(stage["config"]).read_bytes())
            ledger = output / "train.jsonl"
            latest = output / "checkpoints/latest_checkpoint.txt"
            resumed_step = int(latest.read_text().strip().split("_")[-1]) if latest.is_file() else 0
            if ledger.exists():
                lines = ledger.read_text().splitlines()
                if lines and json.loads(lines[-1])["step"] > resumed_step:
                    archive = folder / f"{phase}_abandoned_{time.time_ns()}"
                    archive.mkdir()
                    (archive / "train.jsonl").write_text("\n".join(lines) + "\n")
                    for validation in output.glob("validation-*.json"):
                        if int(validation.stem.split("-")[-1]) > resumed_step:
                            (archive / validation.name).write_bytes(validation.read_bytes())
                    restored = ledger.with_suffix(".recovery.tmp")
                    restored.write_text(
                        "".join(line + "\n" for line in lines if json.loads(line)["step"] <= resumed_step)
                    )
                    restored.replace(ledger)
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node=8",
                "--master_port=29731",
                "-m",
                "paforcing3.train",
                "--sft-toml",
                stage["recipe"],
            ]
            with (folder / f"{phase}.log").open("a") as log:
                process = subprocess.Popen(command, cwd=REPO / "packages/cosmos3", env=env, stdout=log, stderr=subprocess.STDOUT)
                status.update(active_pid=process.pid, updated=time.time())
                write_json(folder / "status.json", status)
                code = process.wait()
            if code or not (Path(stage["checkpoint"]) / "model/.metadata").is_file():
                raise RuntimeError(f"{phase} did not complete successfully (exit={code})")
            status[phase] = "completed"
            write_json(folder / "status.json", status)
        status.update(state="eval_running", eval="running")
        write_json(folder / "status.json", status)
        # Each independent GPU process loads EMA DCP, never a random backbone.
        for stage in manifest["stages"]:
            for source in ("official", "qgf"):
                processes = []
                handles = []
                for rank in range(8):
                    worker = dict(
                        env,
                        CUDA_VISIBLE_DEVICES=str(rank),
                        MASTER_PORT=str(29800 + rank),
                        RANK="0",
                        LOCAL_RANK="0",
                        WORLD_SIZE="1",
                        LOCAL_WORLD_SIZE="1",
                    )
                    output = folder / "evaluation" / stage["phase"] / source
                    log_path = folder / f"eval_{stage['phase']}_{source}_rank{rank}.log"
                    handle = log_path.open("a")
                    handles.append(handle)
                    command = [
                        sys.executable,
                        "-m",
                        "paforcing3.evaluate",
                        "--run-dir",
                        stage["output"],
                        "--checkpoint",
                        stage["checkpoint"],
                        "--output",
                        str(output),
                        "--source",
                        source,
                        "--rank",
                        str(rank),
                        "--world-size",
                        "8",
                        "--steps",
                        "35",
                        "--seed",
                        "7",
                    ]
                    processes.append(
                        subprocess.Popen(command, cwd=REPO, env=worker, stdout=handle, stderr=subprocess.STDOUT)
                    )
                codes = [process.wait() for process in processes]
                for handle in handles:
                    handle.close()
                if any(codes):
                    raise RuntimeError(f"Evaluation failed: {stage['phase']}/{source}: {codes}")
                records = [
                    record
                    for rank in range(8)
                    for record in json.loads((output / f"summary-rank{rank}.json").read_text())
                ]
                from statistics import mean

                assert len({row["episode_id"] for row in records}) == len(records) > 0
                aggregate = {
                    "episodes": len(records),
                    "frames": sum(row["frames"] for row in records),
                    "initial_frames": 5,
                    "sampling_steps": 35,
                    "ema": True,
                    "split": records[0]["split"],
                    "episode_means": {
                        key: mean(row[key] for row in records)
                        if all(row.get(key) is not None for row in records)
                        else None
                        for key in ("psnr_db", "ssim", "rgb_mae", "lpips")
                    },
                }
                write_json(output / "aggregate.json", aggregate)
        status.update(state="completed", eval="completed", updated=time.time())
        write_json(folder / "status.json", status)
    except BaseException as error:
        status.update(state="failed", error=str(error), updated=time.time())
        write_json(folder / "status.json", status)
        raise
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--name")
    parser.add_argument("--launch-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.name)
    else:
        run(args.launch_dir)
