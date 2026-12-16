"""Exercise both real dataset readers without requiring model weights."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def test_pack_and_decode(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, WORLDPACE_HOME=str(tmp_path), PYTHONPATH=os.pathsep.join([str(repo), os.getenv("PYTHONPATH", "")]))
    rows = []
    for i, split in enumerate(["train", "val", "test", "train", "val"]):
        source = "official" if i < 3 else "qgf"
        height = 480 if i < 3 else 240
        frames = np.zeros((25, height, height * 4 // 3, 3), dtype=np.uint8)
        actions = np.arange(24 * 14, dtype=np.float32).reshape(24, 14) + i * 500
        np.savez(tmp_path / f"{i}.npz", rgb=frames, actions=actions)
        rows.append(dict(source=source, id=i, file=f"{i}.npz", task="adjust bottle",
                         split=split, success=False, seed=i, weight=-0.2))
    index = tmp_path / "episodes.json"
    index.write_text(json.dumps(rows))
    subprocess.run([sys.executable, "scripts/prepare_data.py", str(index)], cwd=repo, env=env, check=True)
    manifest = json.loads((tmp_path / "datasets/official/manifest.json").read_text())
    assert max(manifest["action_q99"]) < 500
    report = subprocess.check_output([sys.executable, "-m", "paforcing3.preflight", "--data"],
                                     cwd=repo, env=env, text=True)
    counts = json.loads(report)["data"]
    assert counts["official_sft"]["qgf_clips"] == 0
    full = counts["causal_forcing_motion_feature_align"]
    assert full["official_clips"] == full["qgf_clips"] == 1
