"""Read-only native runtime/data/asset audit; never downloads or allocates a GPU."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

from paforcing3.config import ROOT, FRAMEWORK_COMMIT, Config


def audit(data=False):
    repo = Path(__file__).resolve().parents[1]
    framework = repo / "packages/cosmos3"
    result = {"python": sys.version.split()[0], "framework": str(framework), "packages": {}, "checks": {}}
    for package in ("torch", "transformers", "diffusers", "av", "hydra-core", "natten", "pytest"):
        try:
            result["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][package] = None
    head = subprocess.run(["git", "-C", str(framework), "rev-parse", "HEAD"], capture_output=True, text=True)
    result["framework_commit"] = head.stdout.strip() if head.returncode == 0 else None
    result["checks"]["framework_pinned"] = result["framework_commit"] == FRAMEWORK_COMMIT

    def version_at_least(package, required):
        from packaging.version import Version

        return result["packages"][package] is not None and Version(
            result["packages"][package].split("+")[0]
        ) >= Version(required)

    result["checks"]["native_environment"] = (
        sys.version_info >= (3, 13)
        and version_at_least("torch", "2.10")
        and version_at_least("transformers", "4.57.1")
        and version_at_least("diffusers", "0.39.0")
        and version_at_least("av", "18")
        and result["packages"]["hydra-core"] is not None
        and result["packages"]["natten"] is not None
    )
    result["checks"]["model_dcp"] = (
        Path(os.environ.get("COSMOS3_BASE_DCP", ROOT + "/checkpoints/cosmos3/Cosmos3-Nano")) / "model/.metadata"
    ).is_file()
    result["checks"]["vae"] = Path(
        os.environ.get("WAN_VAE_PATH", ROOT + "/models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
    ).is_file()
    result["checks"]["dino"] = (Path(Config().dino_path) / "config.json").is_file()
    tokenizer = Path(os.environ.get("COSMOS3_TEXT_TOKENIZER", ROOT + "/models/Cosmos3-Nano"))
    result["checks"]["text_tokenizer"] = all(
        (tokenizer / name).is_file() for name in ("tokenizer_config.json", "tokenizer.json", "merges.txt", "vocab.json")
    )
    if data:
        from paforcing3.data.loader import Track1Dataset

        counts = {}
        for setting in ("official_sft", "causal_forcing_motion_feature_align"):
            cfg = Config(setting=setting)
            ds = Track1Dataset(cfg, "train")
            counts[setting] = {
                "official_episodes": len(ds.official.episodes),
                "official_clips": len(ds.official),
                "qgf_episodes": len(ds.qgf.episodes) if ds.qgf else 0,
                "qgf_clips": len(ds.qgf) if ds.qgf else 0,
            }
            for source in (0, 1) if ds.qgf else (0,):
                item = ds[(source, 0)]
                assert tuple(item["video"].shape) == (3, 13, 480, 640)
                assert tuple(item["action"].shape) == (12, 14)
        result["data"] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", action="store_true")
    parser.add_argument("--require-native", action="store_true")
    args = parser.parse_args()
    result = audit(args.data)
    print(json.dumps(result, indent=2))
    if args.require_native and not all(result["checks"].values()):
        raise SystemExit(1)
