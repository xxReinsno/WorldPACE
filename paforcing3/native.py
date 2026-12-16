"""Native MoT subclass. Projector lives inside the FSDP/EMA/DCP network."""

import torch
import torch.nn.functional as F
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetwork
from cosmos_framework.model.generator.mot.domain_aware_linear import DomainAwareLinear
from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy

from paforcing3.config import Config
from paforcing3.model_mixin import PAForcingMixin


class PAForcingDomainAwareLinear(DomainAwareLinear):
    def _grouped_linear(self, x, domain_id):
        # grouped_mm has no autocast policy in Torch 2.10. EMA embeddings are
        # FP32, so cast the selected projection weights to the compute dtype.
        flat_x = x.flatten(0, -2)
        per_sample = flat_x.shape[0] // domain_id.shape[0]
        domains = domain_id.view(-1, 1).expand(-1, per_sample).reshape(-1)
        permutation = torch.argsort(domains)
        sorted_x = torch.gather(flat_x, 0, permutation[:, None].expand(-1, self.input_size))
        counts = torch.histc(domains.to(torch.int32), bins=self.num_domains, min=0, max=self.num_domains - 1).to(
            torch.int32
        )
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        weight = self.fc.weight.view(self.num_domains, self.input_size, self.output_size).to(x.dtype)
        sorted_output = F.grouped_mm(sorted_x, weight, offs=offsets)
        output = torch.scatter(
            torch.empty_like(sorted_output), 0, permutation[:, None].expand(-1, self.output_size), sorted_output
        )
        output = output + self.bias.weight.index_select(0, domains).to(x.dtype)
        return output.view(*x.shape[:-1], self.output_size)


class PAForcingNetwork(Cosmos3VFMNetwork):
    def _encode_text(self, packed_seq):
        packed, dtype = super()._encode_text(packed_seq)
        device_type = packed.device.type
        if torch.is_autocast_enabled(device_type):
            # EMA embeddings stay FP32, while linear projections use autocast.
            # All packed streams and timestep embeddings must use one dtype.
            dtype = torch.get_autocast_dtype(device_type)
            packed = packed.to(dtype)
        return packed, dtype

    def init_weights(self, *args, **kwargs):
        super().init_weights(*args, **kwargs)
        for module in self.paforcing_projector.modules():
            if isinstance(module, nn.Linear):
                module.reset_parameters()

    def _decode_vision(self, packed_seq, last_hidden_state, output_dict, original_latent_shapes=None):
        super()._decode_vision(packed_seq, last_hidden_state, output_dict, original_latent_shapes)
        if self._paforcing_capture:
            features = last_hidden_state[packed_seq.vision.mse_loss_indexes]
            output_dict["paforcing_features"] = self.paforcing_projector(features)


class PAForcingOmniModel(PAForcingMixin, OmniMoTModel):
    def build_net(self, dtype, *, mp_policy=None, lora_enabled=None):
        # Keep EMA master shards FP32, but use the same BF16 forward policy as
        # the trained network. Autocast alone does not cast embeddings or
        # grouped_mm weights and cannot safely run a wholly FP32 EMA network.
        if dtype == torch.float32 and mp_policy is None and self.precision == torch.bfloat16:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
            )
        return super().build_net(dtype=dtype, mp_policy=mp_policy, lora_enabled=lora_enabled)

    def __init__(self, config, paforcing):
        self.paf_cfg = Config(**paforcing).validate()
        if config.parallelism.context_parallel_shard_degree != 1 or config.compile.enabled:
            raise ValueError("PAForcing requires CP=1 and compile disabled for dynamic sampling")
        if config.video_temporal_causal != self.paf_cfg.flags[1]:
            raise ValueError("Causal setting differs from native network configuration")
        if self.paf_cfg.flags[1] and config.joint_attn_implementation != "three_way":
            raise ValueError("Native causal action/vision attention requires three_way packing")
        super().__init__(config)

    def install_attention_dispatch(self, net):
        if self.paf_cfg.flags[1]:
            from paforcing3.causal_compat import install_compat
            install_compat()
        # Native build_net calls this BEFORE cast, FSDP wrapping and to_empty.
        net.__class__ = PAForcingNetwork
        for module in net.modules():
            if isinstance(module, DomainAwareLinear):
                module.__class__ = PAForcingDomainAwareLinear
        with torch.device("meta"):
            net.paforcing_projector = nn.Sequential(nn.Linear(net.hidden_size, 768), nn.SiLU(), nn.Linear(768, 768))
        net.paforcing_projector.requires_grad_(self.paf_cfg.flags[2])
        net._paforcing_capture = False
        super().install_attention_dispatch(net)

    def denoise(self, net=None, data_batch_packed=None, memory=None, video_temporal_causal=None):
        net = net or self.net
        # Preserve projected hidden states across the native denoise return seam.
        output = net(
            packed_seq=data_batch_packed,
            memory=memory,
            video_temporal_causal=video_temporal_causal,
            correct_cp_gradients=self.config.correct_cp_gradients,
        )
        return {
            key: value
            for key, value in output.items()
            if key.startswith("preds_") or key.startswith("lbl_metadata_") or key == "paforcing_features"
        }
