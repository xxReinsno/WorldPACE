from pathlib import Path

from paforcing3.config import SETTINGS, Config
from paforcing3.pipeline import recipe

folder = Path(__file__).resolve().parents[1] / "configs/paforcing3"
folder.mkdir(parents=True, exist_ok=True)
for setting in SETTINGS:
    cfg = Config(setting=setting)
    if setting == "official_sft":
        cfg.forcing_probability = cfg.dino_weight = cfg.motion_weight = 0.0
    cfg.save(folder / f"track1_{setting}.json")
    (folder / f"track1_{setting}.toml").write_text(
        recipe(setting, "${oc.env:COSMOS3_RUN_NAME}", "${oc.env:BASE_CHECKPOINT_PATH}")
    )
print(f"Wrote {len(SETTINGS)} Track1 JSON/TOML recipes to {folder}")
