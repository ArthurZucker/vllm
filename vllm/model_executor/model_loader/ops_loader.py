# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's weight loader: Transformers' `convert_and_load_state_dict_in_model`, each
source sharded on read by the placement vLLM records on the param (`VllmShard`).
What a checkpoint becomes is written in `conversion_mapping.py`; nothing is inferred.
"""

import math
import re
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from copy import deepcopy
from functools import cache

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate, Shard
from transformers.core_model_loading import (
    ConversionOps,
    Transpose,
    WeightConverter,
    WeightTransform,
    convert_and_load_state_dict_in_model,
)
from transformers.distributed.sharding_utils import (
    DtensorShardOperation,
    FusedShardOperation,
)
from transformers.modeling_utils import LoadStateDictConfig

from vllm.distributed import (
    get_ep_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    model_parallel_is_initialized,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.conversion_mapping import (
    from_mapper,
    get_conversion_mapping,
)
from vllm.model_executor.model_loader.weight_ops import PadToParam, _first, _one
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    tensor_shape,
)
from vllm.model_executor.utils import storage_view
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _read(source, dim: int | None = None, start: int = 0, length: int | None = None):
    """`source` (tensor or lazy safetensors slice), `[start, start+length)` of `dim`"""
    if dim is None:
        return source[...]
    index = [slice(None)] * len(tensor_shape(source))
    index[dim] = slice(start, start + length)
    return source[tuple(index)]


def _placement(layer: nn.Module, param: nn.Parameter) -> tuple[int | None, int, int]:
    """(sharded dim, rank, ranks) of a param, as vLLM recorded it"""
    if isinstance(layer, ReplicatedLinear):  # every rank holds all of it
        return None, 0, 1
    if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
        row = isinstance(layer, RowParallelLinear)
        dim = getattr(param, "input_dim" if row else "output_dim", None)
        size = getattr(layer, "tp_size", 1)
        if isinstance(layer, VocabParallelEmbedding) and dim is not None:  # its range
            return (
                dim,
                layer.shard_indices.org_vocab_start_index // param.shape[dim],
                size,
            )
        return dim, getattr(layer, "tp_rank", 0), size
    dim = getattr(param, "shard_dim", None)
    if hasattr(layer, "moe_config"):  # the experts
        config = layer.moe_config.moe_parallel_config
        return dim, config.tp_rank, config.tp_size
    if not model_parallel_is_initialized():  # a model built alone (e.g. a test)
        return dim, 0, 1
    return dim, get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()


def _replicas(layer: nn.Module, shard) -> int:
    """Ranks sharing a shard's rows (kv heads replicated over more ranks)"""
    if (replicas := getattr(layer, "shard_replicas", None)) is not None:
        return replicas.get(shard, 1)
    if isinstance(layer, QKVParallelLinear) and shard in ("k", "v"):
        return layer.num_kv_head_replicas
    return 1


def _plain(param) -> bool:
    """`param` is its checkpoint tensor sharded one way: no padding, retyping, load
    op, replica or partial row, which all need more than one `Shard` to say."""
    return (
        param.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not getattr(param, "partial", False)
        and not getattr(param, "fill_on_reload", False)
        and not getattr(param, "load_ops", None)
        and not getattr(param, "keeps_sent_dtype", None)
        and getattr(param, "shard_replicas", None) is None
    )


def _sharded(layer, leaf, param, index: int, sources: int):
    """`(mesh, placements)` of one source of `param`, or a `FusedShard` for a param
    the checkpoint stores fused, or `None` for a layout a placement cannot say
    (padding, an expert map, `VllmShard` keeps those).

    `index` is the source's position in the converter's `source_patterns`: the q, k
    or v rows of a fused projection are the same param, sharded by different rules.
    """
    if not _plain(param) or not model_parallel_is_initialized():
        return None
    if type(layer) is QKVParallelLinear:  # the fused q/k/v rows, all on dim 0
        group = get_tp_group()
        if (
            layer.tp_size > 1
            and (layer.tp_size, layer.tp_rank)
            == (group.world_size, group.rank_in_group)
            and getattr(layer, "shard_replicas", None) is None
            and getattr(param, "output_dim", 0) == 0
        ):
            if sources == 1:  # q | k | v in one checkpoint tensor: a rule each
                return _fused_qkv(layer, param, group)
            if index == 0:  # q: rank r owns the r-th block of q heads
                return group, [Shard(0)]
            # k/v: rank r owns KV head r // replicas, on the (heads, replicas) mesh
            return _unit_mesh(group, layer.total_num_kv_heads), [Shard(0), Replicate()]
        return None
    moe = getattr(layer, "moe_config", None)
    if moe is None or leaf not in ("w13_weight", "w2_weight"):
        return None
    config = moe.moe_parallel_config
    manager = getattr(layer, "expert_map_manager", None)
    if (
        getattr(manager, "placement_strategy", "linear")
        != "linear"  # not round_robin / EPLB
        or getattr(manager, "num_redundant_experts", 0) != 0
        or getattr(param, "expert_dim", None) != 0
        or getattr(param, "shard_dim", None) is None
        # this rank's experts are the plain `ep_rank * local_experts` block
        or moe.num_local_experts * config.ep_size != moe.num_experts
    ):
        return None
    if config.use_ep:  # the experts on the EP group
        group, dim, ranks = (
            get_ep_group(),
            param.expert_dim,
            (config.ep_size, config.ep_rank),
        )
    elif config.tp_size > 1:  # the intermediate size on the TP group
        group, dim, ranks = (
            get_tp_group(),
            param.shard_dim,
            (config.tp_size, config.tp_rank),
        )
    else:
        return None
    if ranks != (group.world_size, group.rank_in_group):
        return None
    return group, [Shard(dim)]


def _global_shape(shape, mesh: DeviceMesh, placements) -> tuple[int, ...]:
    """The checkpoint's shape of a param this rank holds a shard of"""
    shape = list(shape)
    for mesh_dim, placement in enumerate(placements):
        if (dim := getattr(placement, "dim", None)) is not None:
            shape[dim % len(shape)] *= mesh.shape[mesh_dim]
    return tuple(shape)


@cache
def _mesh(group) -> DeviceMesh:
    """`group`'s ranks as Transformers' placements read them"""
    return DeviceMesh.from_group(group.device_group, current_platform.device_type)


@cache
def _unit_mesh(group, units: int) -> DeviceMesh:
    """`group`'s ranks as `(units, replicas)`, so a rank's unit is `rank // replicas`
    (Transformers' `unit_colwise`: every rank owns whole heads, replicas share one).
    No process groups: shard-on-read only reads the mesh's shape and coordinates."""
    mesh = _mesh(group)
    groups = math.gcd(units, mesh.shape[0])
    replicas = mesh.shape[0] // groups
    return DeviceMesh(
        current_platform.device_type,
        mesh.mesh.reshape(groups, replicas),
        mesh_dim_names=("unit", "unit_replicate"),
        _init_backend=False,
    )


def _fused_qkv(layer, param, group) -> FusedShardOperation:
    """A checkpoint whose `qkv_proj` holds q, k and v: `[Shard(0), Unit(0), Unit(0)]`,
    one segment per shard id, each on the mesh its rule needs."""
    units = {
        "q": layer.total_num_heads,
        "k": layer.total_num_kv_heads,
        "v": layer.total_num_kv_heads,
    }
    segments = []
    for shard in layer.shard_ids:
        # the checkpoint's rows of this shard (a replica keeps its copy of them)
        replicas = _replicas(layer, shard)
        rows = layer._get_shard_size_mapping(shard) * layer.tp_size // replicas
        if replicas == 1:
            mesh, placements = _mesh(group), [Shard(0)]
        else:  # k/v: whole heads, replicated over the ranks that share one
            mesh = _unit_mesh(group, units.get(shard, rows))
            placements = [Shard(0), Replicate()]
        shape = (rows, *param.shape[1:])
        segments.append((rows, DtensorShardOperation(shape, mesh, placements)))
    return FusedShardOperation(segments)


def _dtensor_op(param, mesh_or_group, placements) -> DtensorShardOperation:
    """Transformers' shard-on-read of `param`, on the shape its checkpoint holds"""
    mesh = (
        mesh_or_group if isinstance(mesh_or_group, DeviceMesh) else _mesh(mesh_or_group)
    )
    return DtensorShardOperation(
        _global_shape(param.shape, mesh, placements), mesh, placements
    )


class VllmShard:
    """This rank's slice of one source of a param (`None`: another rank's expert),
    Transformers' `DtensorShardOperation` interface."""

    def __init__(
        self,
        model,
        name,
        param,
        sources: int,
        index: int,
        expert: bool,
        shards=None,
        read_along: bool = False,
    ):
        self.param, self.sources, self.index = param, sources, index
        self.expert = expert
        self.covers = shards  # shards each source fills (`conversion_mapping.Fused`)
        # `conversion.ReadAlong`: not the param's layout, sharded in proportion
        self.read_along = read_along
        self.layer = model.get_submodule(name.rpartition(".")[0])

    def shard_tensor(self, source, tensor_idx=None, device=None, dtype=None):
        layer, param, shape = self.layer, self.param, tensor_shape(source)
        dim, rank, size = _placement(layer, param)
        target = list(param.shape)
        if getattr(param, "expert_dim", None) is not None:
            if self.expert:  # one checkpoint expert, a slice of the experts
                if layer._map_global_expert_id_to_local_expert_id(tensor_idx) == -1:
                    return None
                target, dim = target[1:], None if dim is None else dim - 1
            elif shape[0] > target[0] and len(shape) == len(target):
                # all of them, on disk: this rank's
                ep = layer.moe_config.moe_parallel_config.ep_rank
                source = _read(source, 0, ep * target[0], target[0])
                shape = tensor_shape(source)
        if (
            len(shape) != len(target)
            and dim is not None
            and dim < len(target)
            and not self.read_along  # its own layout, e.g. a per-tensor scale
        ):
            # stored at another rank (an old 4D `A_log`, a 2D conv1d): viewed at the
            # param's, the full length on the sharded dim
            full = list(target)
            full[dim] = 1
            full[dim] = torch.Size(shape).numel() // torch.Size(full).numel()
            source, shape = _read(source).reshape(full), full
        if getattr(param, "partial", False) and rank != 0:  # added once, after reduce
            return torch.zeros(shape, device=device, dtype=dtype or param.dtype)
        if dim is None or len(shape) <= dim or size == 1:
            # replicated: a param as large as one source (GPTQ's `g_idx` in a fused
            # layer) takes the first only
            one = self.sources > 1 and torch.Size(shape).numel() == param.numel()
            tensor = None if one and self.index > 0 else _read(source)
        else:
            tensor = self._slice(source, shape, dim, rank, size, target)
        if tensor is None:
            return None
        # on the device first: no CPU kernel in the loader's threads (OpenMP's pool is
        # invalid there, in a forked worker)
        byte_float = tensor.dtype.is_floating_point and tensor.element_size() == 1
        if param.dtype == torch.uint8 and byte_float:
            # ue8m0 scales, FP4 packed as fp8: their bytes, a cast converts by value
            tensor, dtype = tensor.view(torch.uint8), None
        elif getattr(param, "keeps_sent_dtype", False):
            dtype = None  # FP8 or BF16 as sent (`dequant_linear`)
        elif param.dtype == torch.float32:
            dtype = torch.float32  # an fp32 param (a router bias) is not rounded first
        tensor = tensor.to(device=device)
        for op in getattr(param, "load_ops", ()):  # e.g. A_log's `-exp`, as saved
            tensor = _first(op.convert({"t": [tensor]}, ["t"], ["t"]))
        return tensor.to(dtype=dtype)

    def _slice(self, source, shape, dim, rank, size, target):
        if segments := getattr(self.param, "shard_segments", None):
            return self._segments(source, segments, dim, rank, size)
        layer = self.layer
        shards = getattr(layer, "shard_ids", None) or []
        if self.sources == 1 and len(shards) > 1:  # fused on disk, e.g. `qkv_proj`
            return self._fused_on_disk(source, shards, dim, rank, size)
        if self.covers and self.covers[self.index] > 1:  # a source filling several
            first = sum(self.covers[: self.index])
            covered = shards[first : first + self.covers[self.index]]
            return self._fused_on_disk(source, covered, dim, rank, size)
        if self.covers:  # each source's first shard
            shards = [shards[sum(self.covers[:i])] for i in range(len(self.covers))]
        replicas = 1
        # the source evenly: e.g. sinks, or a requantized checkpoint's tensor
        if getattr(self.param, "shard_even", False) or (
            self.read_along and self.sources == 1
        ):
            local = shape[dim] // size
        elif self.sources == 1:  # the param's own range, e.g. a padded vocab
            local = target[dim]
            replicas = getattr(self.param, "shard_replicas", 1)  # e.g. a kv norm
        else:
            shard = shards[self.index] if self.index < len(shards) else None
            replicas = _replicas(layer, shard)
            local = shape[dim] * replicas // size
        start = min(rank // replicas * local, shape[dim])
        return _read(source, dim, start, min(local, shape[dim] - start))

    def _segments(self, source, segments, dim, rank, size):
        """Segments sharded on their own (Mamba2's [gate, x, B, C, dt]), each
        `(full size, padded extra, replicated)`."""
        pieces, offset = [], 0
        for full, extra, replicated in segments:
            local = full // size
            skip = 0 if replicated else rank * local
            take = max(min(local, full - extra - skip), 0)
            piece = _read(source, dim, offset + skip, take)
            if take < local:
                pad = list(piece.shape)
                pad[dim] = local - take
                piece = torch.cat([piece, piece.new_zeros(pad)], dim=dim)
            pieces.append(piece)
            offset += full - extra
        return torch.cat(pieces, dim=dim)

    def _fused_on_disk(self, source, shards, dim, rank, size):
        """This rank's slice of every segment of a tensor fused on disk"""
        layer, length = self.layer, tensor_shape(source)[dim]
        replicas = [_replicas(layer, shard) for shard in shards]
        rows = [
            layer._get_shard_size_mapping(s) * size // r
            for s, r in zip(shards, replicas)
        ]
        pieces, offset = [], 0
        for full, r in zip(rows, replicas):
            segment = full * length // sum(rows)  # scales, packed: same proportions
            local = segment * r // size
            start = offset + min(rank // r * local, segment)
            pieces.append(
                _read(source, dim, start, min(local, offset + segment - start))
            )
            offset += segment
        return torch.cat(pieces, dim=dim)


class ReadOnDevice:
    """A whole tensor, moved before the cast: a CPU cast in the loader's threads
    breaks in a forked worker (invalid OpenMP pool)"""

    def shard_tensor(self, source, tensor_idx=None, device=None, dtype=None):
        return _read(source).to(device=device).to(dtype=dtype)


class ShardOutputs(ConversionOps):
    """Each output of a whole-tensor op sharded as its own param is"""

    def __init__(self, model: nn.Module):
        self.model = model

    @torch.no_grad
    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        layer_name = kwargs["full_layer_name"]  # the first target's full name
        output = {}
        for pattern, tensor in input_dict.items():
            tensor = _one(tensor)
            name = layer_name.replace(target_patterns[0], pattern)
            try:
                param = self.model.get_parameter(name)
            except AttributeError:
                output[pattern] = tensor  # reported as unexpected
                continue
            sharder = VllmShard(self.model, name, param, 1, 0, False)
            output[pattern] = sharder.shard_tensor(tensor, dtype=tensor.dtype)
        return output


def copy_into(name: str, param: torch.Tensor, value: torch.Tensor) -> None:
    """The default write of a converted value into its param"""
    if isinstance(kept := getattr(param, "keeps_sent_dtype", None), tuple):
        # retyped to the sent dtype (else the last kept), on its own bytes if they fit
        dtype = value.dtype if value.dtype in kept else kept[-1]
        if param.dtype != dtype:
            storage = param.untyped_storage()
            fits = param.is_contiguous() and param.storage_offset() == 0
            fits &= storage.nbytes() >= param.numel() * dtype.itemsize
            param.data = (
                storage_view(storage, 0, param.shape, param.stride(), dtype)
                if fits
                else torch.empty_like(param, dtype=dtype)
            )
        value = value.to(dtype)
    if value.shape != param.shape and value.numel() == param.numel():
        value = value.reshape(param.shape)
    elif getattr(param, "fill_on_reload", False) and value.dim() == param.dim():
        # padded param: each segment (w13: gate, up) gets its rows, the rest zero
        dim = getattr(param, "shard_dim", None) or getattr(param, "output_dim", 0)
        segments = getattr(param, "pad_segments", 1)
        param.data.zero_()
        for v, p in zip(value.chunk(segments, dim), param.data.chunk(segments, dim)):
            p[tuple(slice(0, n) for n in v.shape)].copy_(v)
        return
    try:
        default_weight_loader(param, value)
    except AssertionError as error:  # a shape mismatch: say which param
        raise AssertionError(f"{name}: {error}") from None


LoadInto = Callable[[str, torch.Tensor, torch.Tensor], None]

# `loading_into` stack: the innermost routes nested `load_with_ops` writes
_LOADING_INTO: list[LoadInto] = []


def current_load_into() -> LoadInto:
    """Innermost `loading_into`, else a running layerwise reload's, else `copy_into`"""
    if _LOADING_INTO:
        return _LOADING_INTO[-1]
    from vllm.model_executor.model_loader.reload import layerwise

    return layerwise.reload_load_into if layerwise.reloading() else copy_into


@contextmanager
def loading_into(load_into: LoadInto):
    """Route `load_with_ops` writes in this block through `load_into`"""
    _LOADING_INTO.append(load_into)
    try:
        yield
    finally:
        _LOADING_INTO.pop()


def _padded_converters(model: nn.Module) -> list[WeightConverter]:
    """`PadToParam` for params larger than their tensor (padded vocab, sinks)"""
    return [
        WeightConverter(f"^{re.escape(name)}$", name, operations=[PadToParam()])
        for module_name, module in model.named_modules()
        for param_name, param in module.named_parameters(recurse=False)
        if isinstance(module, VocabParallelEmbedding) or hasattr(param, "pad_value")
        for name in [f"{module_name}.{param_name}" if module_name else param_name]
    ]


@contextmanager
def _lora_unwrapped(model: nn.Module):
    """LoRA wrappers swapped for their `base_layer`, as the checkpoint names them"""
    from vllm.lora.layers.base import BaseLayerWithLoRA

    wrapped = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, BaseLayerWithLoRA)
    ]

    def put(name: str, module: nn.Module) -> None:
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, module)

    for name, wrapper in wrapped:
        put(name, wrapper.base_layer)
    try:
        yield
    finally:
        for name, wrapper in wrapped:
            put(name, wrapper)


def load_weights(
    model: nn.Module, weights: Iterable[tuple[str, torch.Tensor]]
) -> set[str]:
    """Load `weights` into `model`. Returns the params loaded."""
    from vllm.model_executor.models.transformers.conversion import (
        checkpoint_plan,
        read_scales_along,
    )

    with _lora_unwrapped(model):
        # the Transformers backend (`TransformersBase`): its own conversions and plan
        if (custom := getattr(model, "load_weights", None)) is not None:
            return custom(weights)
        conversions, plan = get_conversion_mapping(model), checkpoint_plan(model)
        if plan is not None:  # a requantization reads the scales along
            conversions = read_scales_along(conversions, plan)
            conversions = plan.update_weight_conversions(conversions, model)
        return load_with_ops(model, weights, conversions, plan)


def load_with_ops(
    model: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    conversions: list[WeightTransform] | None = None,
    hf_quantizer=None,
) -> set[str]:
    """Load `weights` into `model` with `conversions` (default: `conversion_mapping`).
    Returns the params loaded."""
    # whole-stream transforms: the model's, then the quant config's
    stream = list(getattr(model, "checkpoint_transforms", []))
    if conversions is None:
        conversions = get_conversion_mapping(model)
    # the quant config's: KV-cache scales onto `attn`, ModelOpt's CSF pairing, ...
    modules = (model, *model.children())
    quant = next(
        (m.quant_config for m in modules if getattr(m, "quant_config", None)), None
    )
    if quant is not None:
        mapper = quant.get_cache_scale_mapper() | quant.get_checkpoint_weight_mapper()
        conversions = [*conversions, *from_mapper(mapper)]
        stream += mapper.weights_transforms
    for transform in stream:
        weights = transform(weights)
    conversions = [*deepcopy(conversions), *_padded_converters(model)]
    # the live params: `state_dict()` (what Transformers passes) drops their attributes
    params = dict(model.named_parameters()) | dict(model.named_buffers())
    write = current_load_into()
    names = {id(p): (n, p) for n, p in params.items()}

    def write_in_place(param: torch.Tensor, value: torch.Tensor) -> None:
        named = names.get(id(param))
        if named is None or named[1] is not param:  # replaced since (a reload)
            live = dict(model.named_parameters()) | dict(model.named_buffers())
            names.update({id(p): (n, p) for n, p in live.items()})
            named = names.get(id(param), ("", param))
        write(named[0], param, value)

    def get_sharding_op(target, _detached, converter, source_pattern):
        param = params.get(target)
        param = model.get_parameter(target) if param is None else param  # tied
        if isinstance(converter, WeightConverter):
            # an op reordering the whole tensor: its output is sharded, not its input
            full = any(
                isinstance(op, Transpose) or getattr(op, "needs_full", False)
                for op in converter.operations
            )
            if len(converter.target_patterns) > 1 or full:  # each output sharded after
                if not any(isinstance(op, ShardOutputs) for op in converter.operations):
                    converter.operations = [*converter.operations, ShardOutputs(model)]
                return ReadOnDevice()
            sources = converter.source_patterns
            index, expert = sources.index(source_pattern), "*" in source_pattern
        else:
            sources, index, expert = [source_pattern], 0, False
        # read along (`conversion.ReadAlong`): each weight source, then its scales
        along = getattr(converter, "along", 1)
        shards = getattr(converter, "shards", None)
        n_sources = len(sources) // along
        # a layout one placement per dim says (or one segment per shard id, for a
        # param the checkpoint stores fused): Transformers shards the source on
        # read, on the whole checkpoint shape (this rank holds a shard of `param`)
        if along == 1 and (shards is None or set(shards) == {1} or n_sources == 1):
            placed = _sharded(
                model.get_submodule(target.rpartition(".")[0]),
                target.rpartition(".")[2],
                param,
                index // along,
                n_sources,
            )
            if isinstance(placed, FusedShardOperation):
                return placed
            if placed is not None:
                return _dtensor_op(param, *placed)
        return VllmShard(
            model,
            target,
            param,
            len(sources) // along,
            index // along,
            expert,
            shards,
            read_along=along > 1,
        )

    if not hasattr(model, "base_model_prefix"):
        # Transformers adds or strips the body prefix from checkpoint keys
        bodies = [
            name
            for name, child in model.named_children()
            if "head" not in name and next(child.parameters(), None) is not None
        ]
        model.base_model_prefix = bodies[0] if len(bodies) == 1 else "model"
    # online quantization builds its layers on `meta`, filled when complete
    device = next(
        (p.device for p in model.parameters() if p.device.type != "meta"),
        torch.device(current_platform.device_type),  # this rank's current device
    )
    config = LoadStateDictConfig(
        weight_mapping=conversions,
        device_map={"": device},
        hf_quantizer=hf_quantizer,
        get_sharding_op=get_sharding_op,
        load_in_place=write_in_place,
    )
    info, _ = convert_and_load_state_dict_in_model(model, dict(weights), config)
    if info.conversion_errors or info.mismatched_keys:  # a tensor that can't load
        raise ValueError(
            f"Loading failed: {list(info.conversion_errors.items())[:4]}; "
            f"mismatched: {sorted(info.mismatched_keys)[:4]}"
        )
    if unexpected := sorted(k for k in info.unexpected_keys if "_dropped_" not in k):
        logger.warning(
            "Checkpoint tensors matching no param (add them to conversion_mapping.py): "
            "%s",
            unexpected[:8],
        )
    # a param the checkpoint lacks, tied to another (an MLM decoder to the embeddings)
    for name, param in params.items():
        if name in info.missing_keys and (source := getattr(param, "tied_to", None)):
            param.data.copy_(params[source].data[: param.shape[0]])
            info.missing_keys.discard(name)
    # params loaded as they were built (e.g. a pooler's Sentence-Transformers projector)
    at_init = {
        n for n, p in model.named_parameters() if getattr(p, "loaded_at_init", 0)
    }
    return {name for name, _ in model.named_parameters()} - info.missing_keys | at_init
