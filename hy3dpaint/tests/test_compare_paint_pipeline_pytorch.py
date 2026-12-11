"""The blockwise attention of the reference-vs-MLX comparison script.

``compare_paint_pipeline_pytorch.py`` runs the reference attention by blocks
of query rows so that a full-size run fits in memory. The comparison is only
worth something if that changes nothing in the reference output.

Needs torch (a dev-only dependency): skipped where it is not installed, CI
included.
"""

import os
import sys

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, os.path.dirname(__file__))

from compare_paint_pipeline_pytorch import attention_by_blocks  # noqa: E402

single_call = torch.nn.functional.scaled_dot_product_attention


@pytest.mark.parametrize(
    "query_shape, key_shape",
    [
        ((3, 5, 700, 64), (3, 5, 700, 64)),  # self-attention, several rows per block
        ((2, 10, 300, 32), (2, 10, 77, 32)),  # cross-attention
        ((4, 1, 900, 48), (4, 1, 900, 48)),  # one head
    ],
)
def test_blocks_give_the_output_of_the_single_call(query_shape, key_shape):
    torch.manual_seed(0)
    query, key, value = torch.randn(query_shape), torch.randn(key_shape), torch.randn(key_shape)
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0].shape)
        return single_call(*args, **kwargs)

    # 256 kB of scores at once: every case above takes several blocks per sample.
    out = attention_by_blocks(counted, block_bytes=2**18)(query, key, value)

    assert len(calls) > query_shape[0]
    assert all(shape[0] == 1 for shape in calls)
    assert sum(shape[-2] for shape in calls) == query_shape[0] * query_shape[-2]
    torch.testing.assert_close(out, single_call(query, key, value), rtol=0, atol=1e-6)


def test_a_block_holds_at_least_one_row():
    torch.manual_seed(0)
    query = key = value = torch.randn(1, 2, 6, 8)
    out = attention_by_blocks(single_call, block_bytes=1)(query, key, value)
    torch.testing.assert_close(out, single_call(query, key, value), rtol=0, atol=1e-6)


def test_small_and_masked_attentions_take_the_single_call():
    torch.manual_seed(0)
    query = key = value = torch.randn(2, 2, 16, 8)
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return single_call(*args, **kwargs)

    attention_by_blocks(counted)(query, key, value)
    mask = torch.zeros(16, 16)
    attention_by_blocks(counted, block_bytes=1)(query, key, value, attn_mask=mask)

    assert len(calls) == 2
    assert calls[1]["attn_mask"] is mask
