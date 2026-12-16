import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from cosmos_framework.utils.callback import Callback
from torch.distributed.fsdp import FSDPModule

from paforcing3.config import Config
from paforcing3.data.loader import Track1Dataset, make_batch


class Diagnostics(Callback):
    def __init__(self, paforcing):
        self.paf_cfg = Config(**paforcing).validate()
        self._validation = None

    def on_train_start(self, model, iteration=0):
        if iteration == 0 and model.config.ema.enabled:
            model.net_ema_worker.copy_to(src_model=model.net, tgt_model=model.net_ema)
        if not dist.is_initialized() or dist.get_rank() == 0:
            path = Path(self.config.job.path_local) / "paforcing.json"
            if path.exists():
                existing = Config.load(path)
                if json.dumps(vars(existing), sort_keys=True) != json.dumps(vars(self.paf_cfg), sort_keys=True):
                    raise ValueError("PAForcing sidecar config differs from resumed run")
            else:
                self.paf_cfg.save(path)
            # Use the inference serializer: the general training YAML loader cannot
            # resolve nested class methods in the native MoT configuration.
            from cosmos_framework.inference.common.config import serialize_config

            serialize_config(self.config.model, path.parent / "inference-model.json")
        if os.environ.get("COSMOS3_VALIDATE_AT_START") == "1":
            self.validate(model, iteration, not dist.is_initialized() or dist.get_rank() == 0)

    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration=0):
        # Native trainer increments iteration after the optimizer update.
        step = iteration
        keys = [
            "loss_total",
            "flow_matching_loss_vision",
            "forcing_used",
            "generated_history_fraction",
            "source_official_fraction",
            "source_qgf_fraction",
        ]
        keys += [key for key in ("loss_dino", "loss_dino_frame", "loss_dino_motion") if key in output_batch]
        values = torch.stack([output_batch[key].detach().float() for key in keys])
        if dist.is_initialized():
            dist.all_reduce(values)
            values /= dist.get_world_size()
        main = not dist.is_initialized() or dist.get_rank() == 0
        if main:
            record = dict(step=step, **dict(zip(keys, values.cpu().tolist())))
            folder = Path(self.config.job.path_local)
            with (folder / "train.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            if step <= 5 or step % 100 == 0:
                print(json.dumps(record), flush=True)
            import wandb

            if wandb.run is not None:
                wandb.log({"paforcing/" + key: value for key, value in record.items() if key != "step"}, step=step)
        if step % 1000 == 0:
            self.validate(model, step, main)

    @torch.no_grad()
    def validate(self, model, step, main):
        if self._validation is None:
            self._validation = Track1Dataset(self.paf_cfg, "val")
        was_training = model.training
        model.eval()
        results = []
        try:
            for source, child in enumerate((self._validation.official, self._validation.qgf)):
                if child is None:
                    continue
                seen = set()
                indexes = []
                for index, (episode_index, _) in enumerate(child.samples):
                    if episode_index not in seen:
                        seen.add(episode_index)
                        indexes.append(index)
                    if len(indexes) == 4:
                        break
                for index in indexes:
                    item = child[index]
                    batch = make_batch([item], self.paf_cfg)
                    sampling = model._sampling_batch(batch, [item["video"]], [item["action"]], history=5)
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        result = model.generate_samples_from_batch(
                            sampling, net=model.net_ema, num_steps=5, guidance=1.0, seed=[self.paf_cfg.seed + index]
                        )
                        predicted = ((model.decode(result["vision"][0]).float().clamp(-1, 1) + 1) / 2)[0, :, 5:]
                    gt = item["video"][:, 5:].to(predicted.device).float() / 255
                    mse = (predicted - gt).square().mean().clamp_min(1e-12)
                    results.append(
                        dict(
                            source="official" if source == 0 else "qgf",
                            key=item["__key__"],
                            psnr_db=float(-10 * mse.log10()),
                            rgb_mae=float((predicted - gt).abs().mean()),
                        )
                    )
            if main:
                (Path(self.config.job.path_local) / f"validation-{step}.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
        finally:
            # Inference has no backward pass to release BF16 FSDP all-gathers.
            # EMA updates must see the original FP32 master shards again.
            for module in reversed(list(model.net_ema.modules())):
                if isinstance(module, FSDPModule):
                    module.reshard()
            if any(parameter.dtype != torch.float32 for parameter in model.net_ema.parameters()):
                raise RuntimeError("EMA validation did not restore FP32 master parameters")
            model.train(was_training)
