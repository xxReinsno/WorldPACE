"""Training behavior separated from heavyweight native imports for CPU contract tests."""

import copy

import torch

from paforcing3.mechanisms import (
    conditioning_pixels,
    feature_pairs,
    forcing_schedule,
    pad_actions,
    paired_motion_loss,
    replace_history,
)


class PAForcingMixin:
    def _token_ids(self, captions):
        return [self.tokenize_text(caption, use_system_prompt=False, is_video=True) for caption in captions]

    def _sampling_batch(self, batch, videos, actions, history):
        result = {
            key: copy.deepcopy(batch[key])
            for key in (
                "raw_action_dim",
                "domain_id",
                "image_size",
                "ai_caption",
                "sequence_plan",
                "mode",
                "fps",
                "conditioning_fps",
                "num_frames",
            )
        }
        result["video"] = [conditioning_pixels(video, history).unsqueeze(0) for video in videos]
        result["action"] = [
            pad_actions(action, self.paf_cfg.max_action_dim) if action.shape[-1] == 14 else action for action in actions
        ]
        result["text_token_ids"] = self._token_ids(result["ai_caption"])
        result["is_preprocessed"] = False
        for plan in result["sequence_plan"]:
            plan.condition_frame_indexes_vision = [0] if history == 1 else [0, 1]
        return result

    @torch.no_grad()
    def _generate_forcing_history(self, batch, step, steps):
        sampling = self._sampling_batch(batch, batch["_forcing_video"], batch["_forcing_action"], history=1)
        was_training = self.training
        self.eval()
        try:
            device_type = torch.device(self.tensor_kwargs["device"]).type
            with torch.autocast(device_type, enabled=device_type == "cuda", dtype=torch.bfloat16, cache_enabled=False):
                result = self.generate_samples_from_batch(
                    sampling,
                    net=self.net,
                    guidance=1.0,
                    seed=[self.paf_cfg.seed + step * 100003 + i for i in range(len(batch["video"]))],
                    num_steps=steps,
                )
                return [
                    ((self.decode(latent).float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[0]
                    for latent in result["vision"]
                ]
        finally:
            self.train(was_training)

    @torch.no_grad()
    def _teacher_targets(self, originals):
        teacher = self.__dict__.get("_paf_teacher")
        if teacher is None:
            from transformers import AutoModel

            teacher = AutoModel.from_pretrained(self.paf_cfg.dino_path, local_files_only=True)
            teacher.requires_grad_(False).eval().to(self.tensor_kwargs["device"])
            self.__dict__["_paf_teacher"] = teacher
        frames = torch.stack(
            [
                video[0]
                .index_select(1, torch.tensor(self.paf_cfg.dino_frames, device=video.device))
                .permute(1, 0, 2, 3)
                for video in originals
            ]
        )
        frames = frames.flatten(0, 1).to(self.tensor_kwargs["device"]).float() / 255
        mean = frames.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = frames.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        hidden = teacher.eval()(pixel_values=(frames - mean) / std).last_hidden_state
        patches = hidden[:, 1 + teacher.config.num_register_tokens :]
        gh, gw = frames.shape[-2] // 16, frames.shape[-1] // 16
        if patches.shape[1:] != (gh * gw, 768):
            raise ValueError("DINOv3 patch/register layout mismatch")
        return patches.reshape(len(originals), 2, gh, gw, 768)

    def training_step(self, data_batch, iteration):
        originals = [video.clone() for video in data_batch["video"]]
        batch = dict(data_batch)
        batch["video"] = [video.clone() for video in originals]
        batch["text_token_ids"] = self._token_ids(batch["ai_caption"])
        used, steps = forcing_schedule(iteration, self.paf_cfg)
        fraction = 0.0
        self.net._paforcing_capture = False
        if used:
            generated = self._generate_forcing_history(batch, iteration, steps)
            fractions = []
            for index, (target, candidate, gap) in enumerate(zip(originals, generated, batch["_forcing_gap"])):
                replaced, current = replace_history(target[0], candidate, int(gap), self.paf_cfg.reanchor_mae)
                batch["video"][index] = replaced.unsqueeze(0)
                fractions.append(current)
            fraction = sum(fractions) / len(fractions)
        self.__dict__["_paf_targets"] = originals
        self.net._paforcing_capture = self.paf_cfg.flags[2]
        try:
            # This avoids the same no_grad/grad autocast-cache interaction seen in Ctrl-World.
            device_type = torch.device(self.tensor_kwargs["device"]).type
            with torch.autocast(device_type, enabled=device_type == "cuda", dtype=torch.bfloat16, cache_enabled=False):
                output, loss = super().training_step(batch, iteration)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite PAForcing loss at {iteration}")
            output.update(
                forcing_used=loss.new_tensor(float(used)),
                generated_history_fraction=loss.new_tensor(fraction),
                source_official_fraction=loss.new_tensor(
                    sum(s == "robotwin_official_v3" for s in batch["source"]) / len(batch["source"])
                ),
                source_qgf_fraction=loss.new_tensor(
                    sum(s == "robotwin_qgf" for s in batch["source"]) / len(batch["source"])
                ),
            )
            return output, loss
        finally:
            self.net._paforcing_capture = False
            self.__dict__.pop("_paf_targets", None)

    def _compute_losses(self, out_net, data_batch_packed, *args, **kwargs):
        loss, values = super()._compute_losses(out_net, data_batch_packed, *args, **kwargs)
        if self.paf_cfg.flags[2]:
            originals = self.__dict__["_paf_targets"]
            student = feature_pairs(
                out_net["paforcing_features"],
                data_batch_packed.vision.token_shapes,
                data_batch_packed.vision.noisy_frame_indexes,
                [video.shape[-2:] for video in originals],
            )
            teacher = self._teacher_targets(originals)
            auxiliary, frame, motion = paired_motion_loss(
                student, teacher, self.paf_cfg.motion_weight if self.paf_cfg.flags[3] else 0.0
            )
            loss = loss + self.paf_cfg.dino_weight * auxiliary
            values.update(loss_dino=auxiliary, loss_dino_frame=frame, loss_dino_motion=motion)
        values["loss_total"] = loss
        return loss, values
