"""Scaled dot-product attention over independent sequences packed into one tensor."""
from collections import defaultdict

import torch
from torch.nn.functional import scaled_dot_product_attention


def masked_sdpa(q, k, v, q_seqlen, kv_seqlen):
    """Apply attention within each sequence without allocating a total-length mask."""
    q, k, v = q[0], k[0], v[0]
    groups = defaultdict(list)
    q_start = kv_start = 0
    for q_len, kv_len in zip(q_seqlen, kv_seqlen):
        if q_len and kv_len:
            groups[q_len, kv_len].append((q_start, kv_start))
        q_start += q_len
        kv_start += kv_len

    result = v.new_zeros(q.shape[0], v.shape[1], v.shape[2])
    for (q_len, kv_len), starts in groups.items():
        # Equal-length windows can share a dispatch. Bound temporary size for large blocks.
        batch_size = max(1, (1 << 23) // (q_len * kv_len))
        q_offsets = torch.arange(q_len, device=q.device)
        kv_offsets = torch.arange(kv_len, device=q.device)
        for start in range(0, len(starts), batch_size):
            positions = torch.tensor(starts[start:start + batch_size], device=q.device)
            q_idx = positions[:, :1] + q_offsets
            kv_idx = positions[:, 1:] + kv_offsets
            output = scaled_dot_product_attention(
                q[q_idx].transpose(1, 2),
                k[kv_idx].transpose(1, 2),
                v[kv_idx].transpose(1, 2),
            )
            result.index_copy_(0, q_idx.flatten(), output.transpose(1, 2).flatten(0, 1).to(result.dtype))
    return result
