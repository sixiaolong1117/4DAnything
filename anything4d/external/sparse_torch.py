"""Inference-only spatial convolutions for the portable SAM 3D runtime.

Build voxel neighbor maps on the CPU and reuse them across layers. Feature
gathers, matrix multiplies and accumulation run on the tensor's device.
"""
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn.modules.utils import _triple


ConvAlgo = SimpleNamespace(Native="native", MaskImplicitGemm="implicit_gemm")


class SparseConvTensor:
    def __init__(self, features, indices, spatial_shape, batch_size, indice_dict=None):
        self._features = features
        self.indices = indices
        self.spatial_shape = tuple(int(s) for s in spatial_shape)
        self.batch_size = batch_size
        self.indice_dict = {} if indice_dict is None else indice_dict

    @property
    def features(self):
        return self._features

    @features.setter
    def features(self, value):
        self._features = value

    def replace_feature(self, features):
        return SparseConvTensor(features, self.indices, self.spatial_shape,
                                self.batch_size, self.indice_dict)

    def dense(self):
        features = self.features.flatten(1)
        dense = features.new_zeros(self.batch_size, *self.spatial_shape, features.shape[1])
        dense[tuple(self.indices.long().unbind(1))] = features
        return dense.movedim(-1, 1).contiguous()


def _voxel_keys(coords, spatial_shape):
    z, y, x = spatial_shape
    return ((coords[:, 0] * z + coords[:, 1]) * y + coords[:, 2]) * x + coords[:, 3]


def _indices(array, device):
    return torch.as_tensor(array, dtype=torch.long, device=device)


def _submanifold_pairs(coords, spatial_shape, offsets, device):
    keys = _voxel_keys(coords, spatial_shape)
    order = np.argsort(keys)
    table = keys[order]
    pairs = []
    for offset in offsets:
        candidate = coords.copy()
        candidate[:, 1:] += offset
        valid = np.flatnonzero(((candidate[:, 1:] >= 0) & (candidate[:, 1:] < spatial_shape)).all(1))
        lookup = _voxel_keys(candidate[valid], spatial_shape)
        pos = table.searchsorted(lookup).clip(max=max(0, len(table) - 1))
        match = table[pos] == lookup
        pairs.append((_indices(order[pos[match]], device), _indices(valid[match], device)))
    return pairs


def _strided_pairs(coords, shape, offsets, stride, device):
    sources, output_keys = [], []
    for offset in offsets:
        origins = coords[:, 1:] - offset
        positions = origins // stride
        valid = ((origins % stride == 0) & (positions >= 0) & (positions < shape)).all(1)
        source = np.flatnonzero(valid)
        sources.append(source)
        output_keys.append(_voxel_keys(np.column_stack((coords[source, 0], positions[source])), shape))

    keys, mapping = np.unique(np.concatenate(output_keys), return_inverse=True)
    output = np.stack(np.unravel_index(keys, (int(coords[:, 0].max()) + 1, *shape)), axis=1)
    ends = np.cumsum([len(source) for source in sources])
    pairs = [(_indices(src, device), _indices(dst, device))
             for src, dst in zip(sources, np.split(mapping, ends[:-1]))]
    return output, pairs


class _SparseConvolution(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias, indice_key):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _triple(kernel_size)
        self.indice_key = indice_key
        # spconv 2.x checkpoint order: [out, kz, ky, kx, in].
        self.weight = nn.Parameter(torch.empty(out_channels, *self.kernel_size, in_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight.flatten(1), a=5 ** 0.5)

    def _convolve(self, features, pairs, out_count):
        weights = self.weight.reshape(self.out_channels, -1, self.in_channels)
        # Accumulate contributions in FP32, including under MPS autocast.
        accum_dtype = torch.float32 if features.dtype in (torch.float16, torch.bfloat16) else features.dtype
        out = features.new_zeros(out_count, self.out_channels, dtype=accum_dtype)
        for i, (source, target) in enumerate(pairs):
            if source.numel():
                contribution = features[source] @ weights[:, i, :].to(features.dtype).T
                out.index_add_(0, target, contribution.to(accum_dtype))
        if self.bias is not None:
            out = out + self.bias.to(accum_dtype)
        return out.to(features.dtype)


class SubMConv3d(_SparseConvolution):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1, bias=True, indice_key=None, algo=None):
        super().__init__(in_channels, out_channels, kernel_size, bias, indice_key)
        self.dilation = _triple(dilation)
        center = np.asarray(self.kernel_size) // 2
        grid = np.asarray(list(product(*(range(k) for k in self.kernel_size))))
        self.offsets = (grid - center) * self.dilation

    def forward(self, tensor):
        key = ("submanifold", self.kernel_size, self.dilation)
        pairs = tensor.indice_dict.get(key)
        if pairs is None:
            coords = tensor.indices.detach().cpu().numpy().astype(np.int64, copy=False)
            pairs = _submanifold_pairs(coords, tensor.spatial_shape, self.offsets, tensor.features.device)
            tensor.indice_dict[key] = pairs
        features = self._convolve(tensor.features, pairs, tensor.indices.shape[0])
        return tensor.replace_feature(features)


class SparseConv3d(_SparseConvolution):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=0,
                 bias=True, indice_key=None, algo=None):
        super().__init__(in_channels, out_channels, kernel_size, bias, indice_key)
        self.stride = _triple(stride)
        self.dilation = _triple(dilation)
        self.padding = _triple(0 if padding is None else padding)
        grid = np.asarray(list(product(*(range(k) for k in self.kernel_size))))
        self.offsets = grid * self.dilation - self.padding

    def forward(self, tensor):
        shape = tuple((n + 2 * p - d * (k - 1) - 1) // s + 1
                      for n, k, d, p, s in zip(tensor.spatial_shape, self.kernel_size,
                                              self.dilation, self.padding, self.stride))
        coords = tensor.indices.detach().cpu().numpy().astype(np.int64, copy=False)
        device = tensor.features.device
        output, pairs = _strided_pairs(coords, shape, self.offsets, self.stride, device)
        indices = torch.as_tensor(output, dtype=tensor.indices.dtype, device=device)
        features = self._convolve(tensor.features, pairs, len(output))
        # Coordinate-dependent caches for the input are restored by the inverse.
        cache = {}
        if self.indice_key is not None:
            cache[self.indice_key] = (tensor, pairs)
        return SparseConvTensor(features, indices, shape, tensor.batch_size, cache)


class SparseInverseConv3d(_SparseConvolution):
    def __init__(self, in_channels, out_channels, kernel_size, bias=True, indice_key=None):
        super().__init__(in_channels, out_channels, kernel_size, bias, indice_key)

    def forward(self, tensor):
        original, pairs = tensor.indice_dict[self.indice_key]
        reversed_pairs = [(target, source) for source, target in pairs]
        features = self._convolve(tensor.features, reversed_pairs, original.indices.shape[0])
        return original.replace_feature(features)
