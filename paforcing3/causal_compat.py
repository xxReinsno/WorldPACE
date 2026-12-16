"""Exact temporal prefix attention for public NATTEN builds without varlen backward.

Each GEN query block attends once to [all UND | its GEN temporal prefix].
This preserves the native three-way mask without the LSE merge pointer contract.
"""
import torch
import torch.nn.functional as F


def causal_prefix_attention(query, key, value, und_key, und_value, layout):
    time, spatial = layout
    if len(query) != time*spatial or len(key) != len(query) or len(value) != len(query):
        raise ValueError('Temporal layout does not match GEN tokens')
    result = []
    for index in range(time):
        stop = (index+1)*spatial
        q = query[index*spatial:stop].transpose(0, 1).unsqueeze(0)
        k = torch.cat((und_key, key[:stop])).transpose(0, 1).unsqueeze(0)
        v = torch.cat((und_value, value[:stop])).transpose(0, 1).unsqueeze(0)
        output = F.scaled_dot_product_attention(q, k, v, enable_gqa=q.shape[1] != k.shape[1])
        result.append(output[0].transpose(0, 1))
    return torch.cat(result)


def install_compat():
    import cosmos_framework.data.generator.sequence_packing.natten as sequence_natten
    import cosmos_framework.model.generator.mot.attention as joint
    from cosmos_framework.model.attention.natten import natten_version_satisfies

    if natten_version_satisfies('0.21.9.dev0') or getattr(joint.three_way_attention, '_paf_prefix', False):
        return
    original_meta = sequence_natten.generate_multi_dim_varlen_parameters
    original_attention = joint.three_way_attention

    def metadata(*args, **kwargs):
        if kwargs.get('requires_grad') and kwargs.get('is_causal') == (True, False):
            if args or any(kwargs.get(key) is not None for key in ('window_size_list', 'stride_list', 'dilation_list')):
                raise ValueError('Prefix compatibility supports full-spatial temporal causality only')
            return {'paf_prefix_layouts': tuple(tuple(x) for x in kwargs['token_layout_list'])}
        return original_meta(*args, **kwargs)

    def attention(packed_query_states, packed_key_states, packed_value_states, natten_metadata,
                  attention_meta=None, packed_key_states_normalized=None):
        if natten_metadata is None or 'paf_prefix_layouts' not in natten_metadata:
            return original_attention(packed_query_states, packed_key_states, packed_value_states, natten_metadata,
                                      attention_meta, packed_key_states_normalized)
        cq, cqo = joint.get_causal_seq(packed_query_states)
        ck, cko = joint.get_causal_seq(packed_key_states)
        cv, _ = joint.get_causal_seq(packed_value_states)
        nk, nko = joint.get_causal_seq(packed_key_states_normalized) if packed_key_states_normalized is not None else (ck, cko)
        fq, fqo = joint.get_full_only_seq(packed_query_states)
        fk, _ = joint.get_full_only_seq(packed_key_states)
        fv, _ = joint.get_full_only_seq(packed_value_states)
        if attention_meta is not None and attention_meta.null_action_supertokens:
            fv = fv.clone()
            starts = joint.drop_pad_segment(packed_query_states, fqo)[:-1].long()
            positions = (starts[:, None]+torch.arange(attention_meta.num_action_tokens_per_supertoken,
                                                     device=starts.device)).reshape(-1)
            fv[positions] = 0
        causal = joint.attention(cq[None], ck[None], cv[None], cumulative_seqlen_Q=cqo, cumulative_seqlen_KV=cko,
                                max_seqlen_Q=packed_query_states['max_causal_len'],
                                max_seqlen_KV=packed_query_states['max_causal_len'], is_causal=True,
                                causal_type=joint.CausalType.DontCare if cqo is cko else joint.CausalType.TopLeft)
        full = torch.zeros_like(fq)
        fo, co = fqo.detach().cpu().tolist(), nko.detach().cpu().tolist()
        for index, layout in enumerate(natten_metadata['paf_prefix_layouts']):
            lo, hi = fo[index:index+2]
            clo, chi = co[index:index+2]
            full[lo:hi] = causal_prefix_attention(fq[lo:hi], fk[lo:hi], fv[lo:hi], nk[clo:chi], cv[clo:chi], layout)
        return joint.from_mode_splits(causal[0].flatten(-2), full.flatten(-2), packed_query_states)

    attention._paf_prefix = True
    sequence_natten.generate_multi_dim_varlen_parameters = metadata
    joint.three_way_attention = attention
