from types import SimpleNamespace

import pytest
import torch

from paforcing3.config import SETTINGS, Config
from paforcing3.data.loader import SourceSampler, make_batch
from paforcing3.mechanisms import (
    conditioning_pixels,
    feature_pairs,
    forcing_schedule,
    pad_actions,
    paired_motion_loss,
    replace_history,
)
from paforcing3.model_mixin import PAForcingMixin


def test_track1_protocol_and_action_semantics():
    cfg = Config().validate()
    assert cfg.domain_id == 17 and cfg.temporal_factor == 4
    actions = torch.linspace(-1, 1, 12 * 14).reshape(12, 14)
    padded = pad_actions(actions)
    torch.testing.assert_close(padded[:, :14], actions)
    assert padded.shape == (12, 64) and not padded[:, 14:].any()
    with pytest.raises(ValueError):
        Config(track=2).validate()


@pytest.mark.parametrize("setting", SETTINGS)
def test_objective_matrix_and_forcing_determinism(setting):
    cfg = Config(setting=setting)
    assert forcing_schedule(0, cfg)[0] is False
    assert forcing_schedule(3000, cfg) == forcing_schedule(3000, cfg)
    if not cfg.flags[0]:
        assert not forcing_schedule(9000, cfg)[0]
    cfg.forcing_probability = 1.0
    assert forcing_schedule(2000, cfg)[0] == cfg.flags[0]


@pytest.mark.parametrize("gap", [2, 6, 10])
def test_forcing_keeps_anchor_future_and_supports_partial_overlap(gap):
    target = torch.full((3, 13, 8, 8), 100, dtype=torch.uint8)
    candidate = torch.full_like(target, 110)
    actual, fraction = replace_history(target, candidate, gap)
    torch.testing.assert_close(actual[:, 0], target[:, 0])
    torch.testing.assert_close(actual[:, 5:], target[:, 5:])
    assert fraction == (min(5, 13 - gap) - 1) / 4
    rejected, fraction = replace_history(target, torch.full_like(target, 255), gap, threshold=0.01)
    torch.testing.assert_close(rejected, target)
    assert fraction == 0


def test_sampling_future_gt_invariance():
    a = torch.randint(0, 256, (3, 13, 8, 8), dtype=torch.uint8)
    b = a.clone()
    b[:, 5:] = 255 - b[:, 5:]
    torch.testing.assert_close(conditioning_pixels(a, 5), conditioning_pixels(b, 5))
    assert not conditioning_pixels(a, 5)[:, 5:].any()


def test_motion_targets_detached_both_frames_train():
    student = torch.randn(1, 2, 4, 4, 8, requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    loss, frame, motion = paired_motion_loss(student, teacher, 0.25)
    loss.backward()
    assert torch.isfinite(loss) and teacher.grad is None
    assert student.grad[:, 0].abs().sum() > 0 and student.grad[:, 1].abs().sum() > 0
    torch.testing.assert_close(loss, frame + 0.25 * motion)


def test_native_noisy_patch_unpack_mapping_and_gradients():
    tokens = torch.randn(12, 8, requires_grad=True)
    pair = feature_pairs(tokens, [(4, 2, 3)], [torch.tensor([2, 3])], [(64, 96)])
    assert pair.shape == (1, 2, 4, 6, 8)
    pair[:, 0].sum().backward()
    assert tokens.grad[:6].abs().sum() > 0 and tokens.grad[6:].abs().sum() == 0
    with pytest.raises(ValueError):
        feature_pairs(tokens[:-1], [(4, 2, 3)], [torch.tensor([2, 3])], [(64, 96)])


def test_global_source_ratio_and_exact_resume():
    ds = SimpleNamespace(official=list(range(31)), qgf=list(range(57)))
    streams = [list(SourceSampler(ds, rank, 8, 16)) for rank in range(8)]
    for step in range(16):
        sources = [stream[step][0] for stream in streams]
        assert sources.count(0) == 2 and sources.count(1) == 6
    for rank in range(8):
        assert list(SourceSampler(ds, rank, 8, 16, start_step=7)) == streams[rank][7:]
    with pytest.raises(ValueError):
        SourceSampler(ds, 0, 2, 16)
    ds.qgf = None
    assert all(source == 0 for source, _ in SourceSampler(ds, 0, 3, 8))


@pytest.mark.parametrize('batch_size', [2, 4])
def test_larger_batch_source_ratio_and_resume(batch_size):
    ds = SimpleNamespace(official=list(range(31)), qgf=list(range(57)))
    streams = [list(SourceSampler(ds, rank, 8, 16, batch_size=batch_size)) for rank in range(8)]
    for stream in streams:
        assert len(stream) == 16 * batch_size
    for step in range(16):
        sources = [source for stream in streams for source, _ in stream[batch_size*step:batch_size*(step+1)]]
        assert sources.count(0) == 2 * batch_size and sources.count(1) == 6 * batch_size
    for rank in range(8):
        assert list(SourceSampler(ds, rank, 8, 16, start_step=7, batch_size=batch_size)) == streams[rank][7*batch_size:]
    ds.qgf = None
    assert all(source == 0 for source, _ in SourceSampler(ds, 0, 8, 16, batch_size=batch_size))


def test_native_batch_shape_and_clean_latent_frames():
    cfg = Config(height=64, width=96)
    item = dict(
        video=torch.zeros(3, 13, 64, 96, dtype=torch.uint8),
        action=torch.zeros(12, 14),
        source="robotwin_official_v3",
        __key__="2:10",
    )
    batch = make_batch([item], cfg, plan_factory=SimpleNamespace)
    assert batch["video"][0].shape == (1, 3, 13, 64, 96)
    assert batch["sequence_plan"][0].condition_frame_indexes_vision == [0, 1]
    assert batch["sequence_plan"][0].condition_frame_indexes_action == list(range(12))
    assert batch["domain_id"][0] == 17 and batch["action"][0].shape == (12, 64)


class Core(torch.nn.Module):
    """Test double at the native training_step boundary; not a Cosmos3 backbone."""

    def __init__(self, cfg):
        super().__init__()
        self.paf_cfg = cfg
        self.net = torch.nn.Linear(1, 1)
        self.tensor_kwargs = {"device": "cpu"}

    def tokenize_text(self, text, **kwargs):
        return torch.tensor([[1, 2]])

    def training_step(self, batch, iteration):
        self.seen = batch["video"][0].clone()
        prediction = self.net(torch.ones(1, 1))
        return {"native": prediction.sum()}, prediction.square().mean()


class Method(PAForcingMixin, Core):
    def _generate_forcing_history(self, batch, step, steps):
        self.sampling_seen = self._sampling_batch(batch, batch["_forcing_video"], batch["_forcing_action"], history=1)
        return [torch.full((3, 13, 64, 96), 110, dtype=torch.uint8)]


def test_training_generation_detach_and_real_future_preserved():
    cfg = Config(height=64, width=96, forcing_probability=1.0, forcing_warmup=0)
    model = Method(cfg)
    item = dict(
        video=torch.full((3, 13, 64, 96), 100, dtype=torch.uint8),
        action=torch.zeros(12, 14),
        source="robotwin_official_v3",
        __key__="0:10",
        forcing_video=torch.full((3, 13, 64, 96), 55, dtype=torch.uint8),
        forcing_action=torch.zeros(12, 14),
        forcing_gap=3,
    )
    batch = make_batch([item], cfg, plan_factory=SimpleNamespace)
    metrics, loss = model.training_step(batch, 7)
    loss.backward()
    assert model.net.weight.grad is not None and metrics["forcing_used"] == 1
    assert not model.sampling_seen["video"][0][:, :, 1:].any()
    torch.testing.assert_close(model.seen[:, :, 5:], batch["video"][0][:, :, 5:])
    torch.testing.assert_close(model.seen[:, :, 0], batch["video"][0][:, :, 0])
    assert (model.seen[:, :, 1:5] == 110).all()
    assert "_paf_targets" not in model.__dict__ and not model.net._paforcing_capture


def test_real_native_sequence_plan_contract():
    from cosmos_framework.data.generator.sequence_packing import SequencePlan

    cfg = Config(height=64, width=96)
    item = dict(
        video=torch.zeros(3, 13, 64, 96, dtype=torch.uint8),
        action=torch.zeros(12, 14),
        source="robotwin_official_v3",
        __key__="0:0",
    )
    plan = make_batch([item], cfg)["sequence_plan"][0]
    assert isinstance(plan, SequencePlan) and plan.action_start_frame_offset == 1
    assert plan.condition_frame_indexes_vision == [0, 1]


def test_real_native_causal_packer_action_visibility_and_future_loss_mask():
    from cosmos_framework.data.generator.sequence_packing import SequencePlan, pack_input_sequence
    from cosmos_framework.model.generator.utils.data_and_condition import GenerationDataClean

    actions = pad_actions(torch.linspace(-1, 1, 168).reshape(12, 14))
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 48, 4, 4, 6)],
        x0_tokens_action=[actions],
        action_domain_id=[torch.tensor(17)],
        raw_action_dim=[torch.tensor(14)],
        fps_vision=torch.tensor([15.0]),
    )
    plan = SequencePlan(
        has_text=True,
        has_vision=True,
        has_action=True,
        condition_frame_indexes_vision=[0, 1],
        condition_frame_indexes_action=list(range(12)),
    )
    packed = pack_input_sequence(
        [plan],
        [[1, 2]],
        clean,
        torch.tensor([[500.0]]),
        {"eos_token_id": 3, "start_of_generation": 4},
        latent_patch_size=2,
        video_temporal_causal=True,
        action_dim=64,
    )
    assert packed.vision.token_shapes == [(4, 2, 3)]
    assert packed.vision.noisy_frame_indexes[0].tolist() == [2, 3]
    assert packed.vision.condition_mask[0].flatten().tolist() == [1, 1, 0, 0]
    assert packed.action.condition_mask[0].all()
    assert not packed.action.tokens[0][:4].any()
    torch.testing.assert_close(packed.action.tokens[0][4:], actions)
    # The native causal supertoken at latent2/RGB8 ends before actions8..11.
    vision_indexes = packed.vision.sequence_indexes.reshape(4, 6)
    cutoff = vision_indexes[2, -1]
    assert (packed.action.sequence_indexes <= cutoff).sum() == 12  # four null + eight real
    assert (packed.action.sequence_indexes[12:] > cutoff).all()


class LossCore(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.paf_cfg = cfg
        self.net = torch.nn.Module()
        self.net.features = torch.nn.Parameter(torch.randn(12, 4))
        self.net.paforcing_projector = torch.nn.Linear(4, 8).requires_grad_(cfg.flags[2])
        self.teacher_tensor = torch.randn(1, 2, 4, 6, 8, requires_grad=True)
        self.teacher_calls = 0
        self.tensor_kwargs = {"device": "cpu"}

    def tokenize_text(self, text, **kwargs):
        return torch.tensor([[1, 2]])

    def training_step(self, batch, iteration):
        native = {
            "preds_vision": self.net.features,
            "paforcing_features": self.net.paforcing_projector(self.net.features),
        }
        packed = SimpleNamespace(
            vision=SimpleNamespace(token_shapes=[(4, 2, 3)], noisy_frame_indexes=[torch.tensor([2, 3])])
        )
        loss, values = self._compute_losses(native, packed)
        return values, loss

    def _compute_losses(self, out_net, packed, **kwargs):
        loss = out_net["preds_vision"].square().mean()
        return loss, {"flow_matching_loss_vision": loss}


class LossMethod(PAForcingMixin, LossCore):
    def _teacher_targets(self, originals):
        self.teacher_calls += 1
        return self.teacher_tensor


@pytest.mark.parametrize("setting", SETTINGS)
def test_all_objectives_backward_teacher_detach_and_projector_participation(setting):
    cfg = Config(setting=setting, height=64, width=96)
    model = LossMethod(cfg)
    item = dict(
        video=torch.zeros(3, 13, 64, 96, dtype=torch.uint8),
        action=torch.zeros(12, 14),
        source="robotwin_official_v3",
        __key__="0:0",
    )
    metrics, loss = model.training_step(make_batch([item], cfg, plan_factory=SimpleNamespace), 0)
    loss.backward()
    assert model.net.features.grad.abs().sum() > 0 and model.teacher_tensor.grad is None
    assert model.teacher_calls == int(cfg.flags[2])
    assert (model.net.paforcing_projector.weight.grad is not None) == cfg.flags[2]
    assert all(torch.isfinite(value).all() for value in metrics.values())


@pytest.mark.parametrize("history,actions_count", [(5, 135), (1, 122), (5, 12)])
def test_full_episode_rollout_partial_final_window_and_recorded_action_alignment(history, actions_count):
    from paforcing3.evaluate import rollout

    class Sampler(PAForcingMixin):
        def __init__(self):
            self.paf_cfg = Config(height=64, width=96)
            self.net = None
            self.inputs = []

        def tokenize_text(self, text, **kwargs):
            return torch.tensor([[1, 2]])

        def generate_samples_from_batch(self, batch, **kwargs):
            self.inputs.append(batch)
            return {"vision": [torch.zeros(1, 48, 4, 4, 6)]}

        def decode(self, latent):
            return torch.zeros(1, 3, 13, 64, 96)

    model = Sampler()
    initial = torch.full((3, history, 64, 96), 99, dtype=torch.uint8)
    actions = torch.arange(actions_count).float().reshape(-1, 1).expand(-1, 14) / actions_count
    predicted, chunks = rollout(model, initial, actions, model.paf_cfg)
    assert len(predicted) == actions_count + 1 and chunks == len(model.inputs)
    assert (predicted[:history] == 99).all()
    assert all(
        not batch["video"][0][:, :, (1 if index == 0 and history == 1 else 5) :].any()
        for index, batch in enumerate(model.inputs)
    )
    first = model.inputs[0]["action"][0]
    torch.testing.assert_close(first[:, :14], actions[:12])
    assert not first[:, 14:].any()
