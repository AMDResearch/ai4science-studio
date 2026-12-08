"""Pure-PyTorch stand-in for the subset of ``torch_scatter`` that HydraGNN imports.

Why: ``torch-scatter`` has no ROCm wheel, and the ROCm PyTorch image (rocm/pytorch ... rocm7.14.1) ships
no ``rocm[devel]`` SDK (no usable hipcc/clang), so the C++/HIP extension cannot be compiled on a login node.
HydraGNN imports ``torch_scatter`` at module level (models/Base.py, models/create.py, ...) but only calls
``scatter(...)`` and ``scatter_add(...)``. These are implemented with ``Tensor.scatter_add_`` /
``scatter_reduce_``, which run on any device. Same semantics as torch-scatter 2.1.2 for these functions
(``reduce`` in sum/add/mean/min/max/mul). ``scatter_max``/``scatter_min`` return ``(values, argmax)``
in torch-scatter; the argmax is not implemented, so they raise. Not a performance substitute for the real
extension; replace it with the real package when a ROCm build is available.
"""
from __future__ import annotations

import torch

__version__ = "2.1.2+pure-torch-shim"


def _broadcast(index: torch.Tensor, src: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim = src.dim() + dim
    if index.dim() == 1:
        for _ in range(dim):
            index = index.unsqueeze(0)
    while index.dim() < src.dim():
        index = index.unsqueeze(-1)
    return index.expand_as(src)


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    if dim < 0:
        dim = src.dim() + dim
    index = _broadcast(index, src, dim)
    if out is None:
        if dim_size is None:
            dim_size = int(index.max()) + 1 if index.numel() else 0
        size = list(src.size())
        size[dim] = dim_size
        out = torch.zeros(size, dtype=src.dtype, device=src.device)
        include_self = True
        if reduce in ("min", "max", "mul"):
            out = torch.full(size, 1 if reduce == "mul" else 0, dtype=src.dtype, device=src.device)
            include_self = False
    else:
        include_self = True
    if reduce in ("sum", "add"):
        return out.scatter_add_(dim, index, src)
    if reduce == "mean":
        total = out.scatter_add_(dim, index, src)
        count = torch.zeros_like(total).scatter_add_(dim, index, torch.ones_like(src)).clamp_(min=1)
        return total / count if total.is_floating_point() else torch.div(total, count, rounding_mode="floor")
    if reduce in ("min", "max", "mul"):
            out = torch.full(size, 1 if reduce == "mul" else 0, dtype=src.dtype, device=src.device)
            include_self = False
    else:
        include_self = True
    if reduce in ("sum", "add"):
        return out.scatter_add_(dim, index, src)
    if reduce == "mean":
        total = out.scatter_add_(dim, index, src)
        count = torch.zeros(total.size(dim), dtype=src.dtype, device=src.device)
        count.scatter_add_(0, index[(0,) * dim + (slice(None),) + (0,) * (src.dim() - dim - 1)] if src.dim() > 1 else index,
                           torch.ones(index.size(dim), dtype=src.dtype, device=src.device) if False else
                           torch.ones_like(index[(0,) * dim + (slice(None),) + (0,) * (src.dim() - dim - 1)], dtype=src.dtype))
        count.clamp_(min=1)
        shape = [1] * total.dim()
        shape[dim] = -1
        return total / count.view(shape) if total.is_floating_point() else torch.div(total, count.view(shape), rounding_mode="floor")
    if reduce in ("min", "max", "mul"):
        name = {"min": "amin", "max": "amax", "mul": "prod"}[reduce]
        return out.scatter_reduce_(dim, index, src, reduce=name, include_self=include_self)
    raise ValueError(f"unsupported reduce: {reduce}")


def scatter_add(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "sum")


scatter_sum = scatter_add


def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "mean")


def scatter_mul(src, index, dim=-1, out=None, dim_size=None):
    return scatter(src, index, dim, out, dim_size, "mul")


def scatter_min(src, index, dim=-1, out=None, dim_size=None):
    raise NotImplementedError("shim: scatter_min needs argmin, not provided")


def scatter_max(src, index, dim=-1, out=None, dim_size=None):
    raise NotImplementedError("shim: scatter_max needs argmax, not provided")
