"""Register native Hydra experiments; TOML remains the official entry format."""

import copy
import os
from dataclasses import asdict

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_fd_droid_posttrain import (
    action_fd_droid_posttrain,
)
from cosmos_framework.utils.lazy_config import LazyDict
from hydra.core.config_store import ConfigStore

from paforcing3.config import ROOT, SETTINGS, Config


def register():
    for setting in SETTINGS:
        cfg = Config(setting=setting, batch_size=int(os.environ.get("COSMOS3_BATCH_SIZE", "4")))
        if setting == "official_sft":
            cfg.forcing_probability = cfg.dino_weight = cfg.motion_weight = 0.0
        node = copy.deepcopy(action_fd_droid_posttrain)
        model = node["model"]["config"]
        model.update(
            video_temporal_causal=cfg.flags[1],
            joint_attn_implementation="three_way" if cfg.flags[1] else "two_way",
            causal_training_strategy="none",
            resolution="480",
            max_num_tokens_after_packing=8192,
            release_cp_raw_batch_after_preprocessing=False,
        )
        model["compile"]["enabled"] = False
        model["tokenizer"]["encode_exact_durations"] = [13]
        model["vlm_config"]["tokenizer"]["pretrained_model_name"] = os.environ.get(
            "COSMOS3_TEXT_TOKENIZER", ROOT + "/models/Cosmos3-Nano"
        )
        model["parallelism"].update(
            context_parallel_shard_degree=1, data_parallel_shard_degree=8, data_parallel_replicate_degree=1
        )
        model["rectified_flow_training_config"].update(loss_scale=1.0, normalize_loss_by_active=True)
        node["model"]["_target_"] = "paforcing3.native.PAForcingOmniModel"
        node["model"]["paforcing"] = asdict(cfg)
        node["optimizer"].update(lr=1e-5, lr_multipliers={}, optimizer_type="AdamW")
        node["optimizer"]["keys_to_select"].append("paforcing_projector")
        node["scheduler"].update(f_max=[1.0], f_min=[1.0], f_start=[1.0], warm_up_steps=[0])
        node["trainer"].update(
            seed=7, max_iter=20000, grad_accum_iter=1, logging_iter=20, run_validation=False, save_zero_checkpoint=False
        )
        node["trainer"]["callbacks"].pop("compile_tokenizer", None)
        # Upstream's internal CUPTI profiler is absent in public environments.
        node["trainer"]["straggler_detection"]["enabled"] = False
        node["trainer"]["callbacks"]["paforcing"] = {
            "_target_": "paforcing3.callbacks.Diagnostics",
            "paforcing": asdict(cfg),
        }
        node["checkpoint"].update(
            save_iter=5000,
            strict_resume=True,
            load_training_state=False,
            dcp_async_mode_enabled=False,
            keys_to_skip_loading=["net_ema."] + (["paforcing_projector"] if setting == "official_sft" else []),
        )
        node["dataloader_train"] = LazyDict(
            {"_target_": "paforcing3.data.loader.Track1Loader", "paforcing": asdict(cfg)}
        )
        node["dataloader_val"] = None
        ConfigStore.instance().store(
            group="experiment", package="_global_", name="paforcing3_track1_" + setting, node=node
        )
