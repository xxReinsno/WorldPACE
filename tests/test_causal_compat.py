import pytest
import torch
import torch.nn.functional as F

from paforcing3.causal_compat import causal_prefix_attention


@pytest.mark.parametrize('kv_heads', [2, 4])
def test_causal_prefix_forward_and_gradients_equal_full_mask(kv_heads):
    torch.manual_seed(7)
    values = [torch.randn(n, h, 8, dtype=torch.float64, requires_grad=True)
              for n, h in [(12, 4), (12, kv_heads), (12, kv_heads), (3, kv_heads), (3, kv_heads)]]
    q, k, v, uk, uv = values
    actual = causal_prefix_attention(q, k, v, uk, uv, (4, 3))
    mask = torch.cat((torch.ones(12, 3, dtype=torch.bool),
                      torch.arange(12)[:, None]//3 >= torch.arange(12)[None, :]//3), dim=1)
    expected = F.scaled_dot_product_attention(q.transpose(0, 1)[None], torch.cat((uk, k)).transpose(0, 1)[None],
                 torch.cat((uv, v)).transpose(0, 1)[None], attn_mask=mask, enable_gqa=kv_heads != 4)[0].transpose(0, 1)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    weight = torch.randn_like(actual)
    got = torch.autograd.grad((actual*weight).sum(), values, retain_graph=True)
    reference = torch.autograd.grad((expected*weight).sum(), values)
    for a, b in zip(got, reference):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_future_generation_tokens_have_zero_effect_on_earlier_blocks():
    torch.manual_seed(9)
    q, k, v = [torch.randn(12, 2, 8, requires_grad=True) for _ in range(3)]
    uk, uv = [torch.randn(1, 2, 8) for _ in range(2)]
    original = causal_prefix_attention(q, k, v, uk, uv, (4, 3))
    changed = v.detach().clone(); changed[3:] += 100
    perturbed = causal_prefix_attention(q, k, changed, uk, uv, (4, 3))
    torch.testing.assert_close(original[:3], perturbed[:3], atol=0, rtol=0)
    dk, dv = torch.autograd.grad(original[:3].sum(), (k, v))
    assert dk[3:].count_nonzero() == dv[3:].count_nonzero() == 0
