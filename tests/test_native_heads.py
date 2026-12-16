"""Exercise the real native vision decoder/head seam on CPU, with a tiny language stub."""

import torch
from cosmos_framework.data.generator.sequence_packing import SequencePlan, pack_input_sequence
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetworkConfig
from cosmos_framework.model.generator.utils.data_and_condition import GenerationDataClean
from torch import nn
from transformers import PretrainedConfig

from paforcing3.native import PAForcingNetwork


def test_ema_forward_policy_keeps_fp32_master_shards(monkeypatch):
    from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel

    from paforcing3.native import PAForcingOmniModel

    model = PAForcingOmniModel.__new__(PAForcingOmniModel)
    nn.Module.__init__(model)
    model.precision = torch.bfloat16
    monkeypatch.setattr(OmniMoTModel, 'build_net', lambda self, **kwargs: kwargs)
    result = model.build_net(dtype=torch.float32)
    assert result['dtype'] == torch.float32
    assert result['mp_policy'].param_dtype == torch.bfloat16
    assert result['mp_policy'].reduce_dtype == torch.float32
    assert result['mp_policy'].cast_forward_inputs is False
    existing = object()
    assert model.build_net(dtype=torch.float32, mp_policy=existing)['mp_policy'] is existing


def test_fp32_ema_embedding_uses_autocast_dtype_for_packed_stream():
    # Embeddings do not participate in autocast, unlike the vision projection.
    # This reproduces the EMA mismatch that previously killed validation.
    from types import SimpleNamespace

    net = PAForcingNetwork.__new__(PAForcingNetwork)
    nn.Module.__init__(net)
    net.hidden_size = 16
    net.language_model = nn.Module()
    net.language_model.model = nn.Module()
    net.language_model.model.embed_tokens = nn.Embedding(32, 16)
    packed = SimpleNamespace(text_ids=torch.tensor([1, 2]), text_indexes=torch.tensor([0, 3]), sequence_length=4)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        tokens, dtype = net._encode_text(packed)
        assert dtype == tokens.dtype == torch.bfloat16
        assert net.language_model.model.embed_tokens.weight.dtype == torch.float32
        tokens.scatter_add_(0, torch.tensor([[1]*16]), torch.ones(1, 16, dtype=dtype))
        tokens.sum().backward()
    assert torch.isfinite(net.language_model.model.embed_tokens.weight.grad).all()
    tokens, dtype = net._encode_text(packed)
    assert dtype == tokens.dtype == torch.float32


def test_native_decoder_projector_backward_and_state_dict():
    class TinyLanguage(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(
                hidden_size=16, num_attention_heads=2, num_key_value_heads=2, head_dim=8, num_hidden_layers=1
            )
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(32, 16)

        def init_weights(self, buffer_device=None):
            pass

    language = TinyLanguage()
    config = Cosmos3VFMNetworkConfig(
        vlm_config=language.config,
        vision_gen=True,
        action_gen=False,
        latent_channel_size=48,
        latent_patch_size=2,
        joint_attn_implementation="three_way",
        video_temporal_causal=True,
    )
    net = PAForcingNetwork(language, config)
    net.paforcing_projector = nn.Sequential(nn.Linear(16, 768), nn.SiLU(), nn.Linear(768, 768))
    net._paforcing_capture = True
    net.init_weights(buffer_device=torch.device("cpu"))
    plan = SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0, 1])
    clean = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[torch.randn(1, 48, 4, 4, 6)],
        fps_vision=torch.tensor([15.0]),
    )
    packed = pack_input_sequence(
        [plan],
        [[1]],
        clean,
        torch.tensor([[500.0]]),
        {"eos_token_id": 2, "start_of_generation": 3},
        latent_patch_size=2,
        video_temporal_causal=True,
    )
    hidden = torch.randn(packed.sequence_length, 16, requires_grad=True)
    output = {}
    net._decode_vision(packed, hidden, output)
    assert output["preds_vision"][0].shape == (1, 48, 4, 4, 6)
    assert output["paforcing_features"].shape == (12, 768)
    loss = output["preds_vision"][0].square().mean() + output["paforcing_features"].square().mean()
    loss.backward()
    assert hidden.grad.abs().sum() > 0
    assert net.paforcing_projector[0].weight.grad.abs().sum() > 0
    assert net.llm2vae.weight.grad.abs().sum() > 0
    assert "paforcing_projector.0.weight" in net.state_dict()


def test_saved_training_config_restores_inference_subclass_without_teacher(tmp_path, monkeypatch):
    # The CPU-only development interpreter is 3.11; production is pinned to 3.13.
    # Upstream's inference CLI imports the 3.12 typing decorator at import time.
    import typing

    from typing_extensions import override

    monkeypatch.setattr(typing, "override", override, raising=False)
    from pathlib import Path

    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml
    from cosmos_framework.inference.common.config import serialize_config, structure_config
    from omegaconf import DictConfig

    from paforcing3.evaluate import inference_config
    from paforcing3.register import register

    monkeypatch.setenv("COSMOS3_RUN_NAME", "cpu_config_test")
    monkeypatch.setenv("BASE_CHECKPOINT_PATH", "/unused/base")
    monkeypatch.setenv("WAN_VAE_PATH", "/unused/vae.pth")
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(tmp_path))
    register()
    recipe = Path(__file__).resolve().parents[1] / "configs/paforcing3/track1_causal_forcing_motion_feature_align.toml"
    config = load_experiment_from_toml(str(recipe))
    serialize_config(config.model, tmp_path / "inference-model.json")
    restored = inference_config(tmp_path)
    assert restored.model["_target_"] == "paforcing3.native.PAForcingOmniModel"
    assert restored.model["paforcing"]["setting"] == "causal_forcing_motion_feature_align"
    assert restored.parallelism["data_parallel_shard_degree"] == 1
    assert restored.parallelism["enable_inference_mode"] is True
    assert restored.compile["enabled"] is False
    structured = structure_config(restored.model, DictConfig)
    assert structured._target_ == "paforcing3.native.PAForcingOmniModel"
    assert structured.config.parallelism.enable_inference_mode is True
