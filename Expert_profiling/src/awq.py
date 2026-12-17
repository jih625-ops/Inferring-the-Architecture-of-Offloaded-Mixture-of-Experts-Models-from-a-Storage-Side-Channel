"""AWQ GEMM 4-bit tensor unpacking for the pinned Mixtral checkpoint.

The packed column order matches AutoAWQ's GEMM format.  This module performs
dequantization with ordinary PyTorch operators so it works on this GPU without
an architecture-specific AWQ extension.  It is intentionally not a fast GEMM.
"""
from __future__ import annotations

import torch

AWQ_REVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


def dequantize_gemm(qweight: torch.Tensor, qzeros: torch.Tensor,
                    scales: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Return an FP16 linear weight in PyTorch's [out, in] orientation."""
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise TypeError("AWQ qweight and qzeros must be int32")
    if qweight.shape[0] != scales.shape[0] * group_size:
        raise ValueError("AWQ group size does not match qweight")
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)
    order = torch.tensor(AWQ_REVERSE_ORDER, device=qweight.device)
    weights = ((qweight.unsqueeze(-1) >> shifts) & 15)[..., order].reshape(qweight.shape[0], -1)
    zeros = ((qzeros.unsqueeze(-1) >> shifts) & 15)[..., order].reshape(qzeros.shape[0], -1)
    if weights.shape[1] != scales.shape[1] or zeros.shape != scales.shape:
        raise ValueError("AWQ packed tensor shapes do not match scales")
    # AutoAWQ stores one zero point and scale per 128 input features.
    weights = (weights.to(scales.dtype) - zeros.repeat_interleave(group_size, dim=0).to(scales.dtype))
    weights *= scales.repeat_interleave(group_size, dim=0)
    return weights.transpose(0, 1).contiguous()


def packed_view(raw: torch.Tensor, spec: dict, name: str) -> torch.Tensor:
    """Interpret a packed expert's byte buffer without copying it."""
    item = spec[name]
    offset, nbytes = item["offset"], item["nbytes"]
    dtype = {"int32": torch.int32, "float16": torch.float16}[item["dtype"]]
    return raw[offset:offset + nbytes].view(dtype).reshape(item["shape"])
