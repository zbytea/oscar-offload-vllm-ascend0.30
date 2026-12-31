"""Translate v0.30 layer-outer descriptors into grouped OSCAR byte views.

A block ID belongs to one group. Pure OSCAR packs four FULL layers into
a pair of slabs. Mixed keeps native K and V dense and moves the GDN
convolutions into two of the 34 slabs on a recurrent block ID.
"""

from dataclasses import dataclass, replace

from .runtime_api import OscarReadinessError


def _grouped(spec):
    return getattr(spec, "compact_gdn", False) or getattr(spec, "mixed_gdn", False)


def _validate(config):
    from vllm.v1.kv_cache_interface import MambaSpec

    from .specs import OscarFullAttentionSpec

    groups = config.kv_cache_groups
    if len(groups) != 4 or len(config.kv_cache_tensors) != 4 or config.num_blocks < 1:
        raise OscarReadinessError("compact GDN requires the four native v0.30 group descriptors")
    full, *states = groups
    spec = full.kv_cache_spec
    if (not isinstance(spec, OscarFullAttentionSpec) or not _grouped(spec)
            or len(full.layer_names) != 17 or spec.metadata_block_view
            or any(g.host_resident for g in groups)):
        raise OscarReadinessError("compact GDN requires one physical 17-layer FULL group on device")

    first = states[0]
    gdn = first.kv_cache_spec
    # Compare all native flags as well as the full recurrent state spec.
    if (not isinstance(gdn, MambaSpec) or first.is_eagle_group
            or any(len(g.layer_names) != 16 or replace(g, layer_names=first.layer_names) != first
                   for g in states)):
        raise OscarReadinessError("compact GDN requires three equivalent 16-layer state groups")
    page = MIXED_PAGE if spec.mixed_gdn else PAGE
    if (gdn.page_size_bytes != page or gdn.real_page_size_bytes != STATE or spec.page_size_bytes != page
            or gdn.block_size != spec.native_mamba_block_size
            or gdn.mamba_cache_mode != spec.native_mamba_cache_mode):
        raise OscarReadinessError("compact GDN recurrent state geometry differs from the FULL page")

    names = [name for group in groups for name in group.layer_names]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise OscarReadinessError("compact GDN requires distinct layer names")
    layer_bytes = page * config.num_blocks
    for group, desc in zip(groups, config.kv_cache_tensors, strict=True):
        # In the layer-outer v0.30 plan each group aliases owner zero first.
        # Matching names in order preserves the worker's per-owner slot index.
        if (desc.layers != group.layer_names or desc.host_resident or desc.offset != 0
                or desc.block_stride != page or desc.layer_stride != layer_bytes
                or desc.size != 17 * layer_bytes):
            raise OscarReadinessError("compact GDN requires the original layer-outer owner order")


def regroup(configs):
    """Return a common two-group GDN assignment for all participating workers."""
    if not any(_grouped(group.kv_cache_spec)
               for config in configs for group in config.kv_cache_groups):
        return configs

    reference = configs[0]
    for config in configs:
        _validate(config)
        if (config.num_blocks != reference.num_blocks
                or config.kv_cache_groups != reference.kv_cache_groups):
            raise OscarReadinessError("compact GDN requires matching layers, groups and pool size on every rank")

    result = []
    for config in configs:
        full, left, right, extra = config.kv_cache_groups
        # Preserve canonical layer order within each original group for
        # prefix checkpoints and offload. Local views are assigned below.
        groups = [
            full,
            replace(left, layer_names=left.layer_names + extra.layer_names[:8]),
            replace(right, layer_names=right.layer_names + extra.layer_names[8:]),
        ]
        # A new dataclass also drops cached group IDs from the native plan.
        result.append(replace(config, kv_cache_groups=groups))
    return result


PACKED = 2304 * 144
WINDOW = 326 * 1024  # 323 * (K256 + V256 BF16 + int64 tag), rounded up to 2 KiB
PAGE = PACKED + WINDOW
CONV, SSM = 30720, 393216
STATE = CONV + SSM
MIXED_PAGE = 2 * SSM
INVALID_TAG = -(1 << 63)  # also four finite BF16 zeros when aliased as a GDN state


@dataclass(frozen=True)
class Placement:
    packed_offset: int
    packed_stride: int
    window_offset: int
    window_stride: int


def placements(config):
    """Offsets are relative to the quartet's data_ptr(), in bytes."""
    n = config.num_blocks
    return {
        name: Placement(i % 4 * PACKED, width * PACKED,
                        n * width * PACKED + i % 4 * WINDOW, width * WINDOW)
        for i, name in enumerate(config.kv_cache_groups[0].layer_names)
        for width in (4 if i < 16 else 1,)
    }


def _validate_worker(config):
    # Profiling can allocate a temporary pool before engine-core regrouping.
    groups = config.kv_cache_groups
    if len(groups) == 4:
        _validate(config)
        return
    if len(groups) != 3 or [len(g.layer_names) for g in groups] != [17, 24, 24]:
        raise OscarReadinessError("compact GDN requires 17 FULL and 2 x 24 recurrent layers")
    full, left, right = groups
    original = [full, replace(left, layer_names=left.layer_names[:16]),
                replace(right, layer_names=right.layer_names[:16]),
                replace(left, layer_names=left.layer_names[16:] + right.layer_names[16:])]
    _validate(replace(config, kv_cache_groups=original))


def allocate_views(config, specs, allocate):
    """Build a single backing and return its layer and physical copy views.

    Copy-on-write must copy each slab once, including unused bytes, independent
    of the type assigned to an ID. The two slabs have different row strides.
    """
    _validate_worker(config)
    if {name: g.kv_cache_spec for g in config.kv_cache_groups for name in g.layer_names} != specs:
        raise OscarReadinessError("compact GDN worker and planner specs differ")
    n = config.num_blocks
    if config.kv_cache_groups[0].kv_cache_spec.mixed_gdn:
        return _mixed_views(config, allocate)
    size = 17 * n * PAGE
    backing = allocate(size)
    if backing.element_size() != 1 or backing.shape != (size,) or backing.stride() != (1,):
        raise OscarReadinessError("compact GDN requires exactly one contiguous byte allocation")
    owners, segments = [], []
    for i, width in enumerate((4, 4, 4, 4, 1)):
        owner = backing.narrow(0, i * 4 * n * PAGE, n * width * PAGE)
        owners.append(owner)
        cut = n * width * PACKED
        segments.extend((owner[:cut].view(n, width * PACKED),
                         owner[cut:].view(n, width * WINDOW)))
    raw = {}
    for group_index, group in enumerate(config.kv_cache_groups):
        lanes = 4 if group_index == 0 else 6
        for i, name in enumerate(group.layer_names):
            raw[name] = owners[i // lanes]
    return raw, segments


def state_views(config, raw):
    """Each state row is contiguous. Only the block dimension is strided.

    The native MTP state-copy kernel uses data_ptr + block_id * stride(0)
    and copies one dense row (or the accepted suffix of the SD convolution).
    """
    if config.kv_cache_groups[0].kv_cache_spec.mixed_gdn:
        return _mixed_states(config, raw)
    n = config.num_blocks
    result = {}
    for group in config.kv_cache_groups[1:]:
        spec = group.kv_cache_spec
        for i, name in enumerate(group.layer_names):
            owner = raw[name]
            slab, slot = divmod(i % 6, 3)
            stride = 4 * (WINDOW if slab else PACKED)
            start = 4 * n * PACKED if slab else 0
            rows = owner.narrow(0, start, n * stride).view(n, stride)
            states = []
            offset = slot * STATE
            for shape, dtype, size in zip(spec.shapes, spec.dtypes, (30720, 393216), strict=True):
                view = rows.narrow(1, offset, size).view(dtype).view(n, *shape)
                # view() may collapse the outer stride in a one-block profiling pool.
                view = view.as_strided(view.shape, (stride // view.element_size(), *view.stride()[1:]))
                if not view[0].is_contiguous() or view.stride(0) * view.element_size() != stride:
                    raise OscarReadinessError(f"{name}: non-dense GDN state or unexpected stride")
                states.append(view)
                offset += size
            result[name] = tuple(states)
    return result


def packed_geometry(state):
    placement = getattr(state, "compact", None)
    if placement is not None:
        return placement.packed_offset, placement.packed_stride
    return state.num_blocks * state.spec.conv_bytes, state.spec.ssm_bytes


def _mixed_views(config, allocate):
    """One physical ID maps to the same row of 34 contiguous BF16 slabs.

    Each FULL owns [K[N], V[N]]. INT2 uses these as [packed[N], window[N]].
    On a recurrent ID the first 24 slabs hold SSM, the next two hold conv.
    Each GDN group owns its own IDs, so both groups can use the same offsets.
    """
    n = config.num_blocks
    full, *groups = config.kv_cache_groups
    size = 17 * n * MIXED_PAGE
    backing = allocate(size)
    if backing.element_size() != 1 or backing.shape != (size,) or backing.stride() != (1,):
        raise OscarReadinessError("mixed GDN requires exactly one contiguous byte allocation")
    raw = {name: backing.narrow(0, i * n * MIXED_PAGE, n * MIXED_PAGE)
           for i, name in enumerate(full.layer_names)}
    # Map the opaque recurrent entry to its SSM owner. The actual SD conv
    # address is resolved separately in _mixed_states at bind time.
    for group in groups:
        for i, name in enumerate(group.layer_names):
            raw[name] = raw[full.layer_names[i // 2]]
    # Each native copy/clear must operate on a single page ID in each slab.
    return raw, list(backing.view(34, n, SSM).unbind(0))


def _mixed_states(config, raw):
    n = config.num_blocks
    full, *groups = config.kv_cache_groups
    conv_owner = raw[full.layer_names[12]].view(2, n, SSM)
    states = {}
    for group in groups:
        spec = group.kv_cache_spec
        for i, name in enumerate(group.layer_names):
            side, slot = divmod(i, 12)
            conv = conv_owner[side].narrow(1, slot * CONV, CONV)
            ssm = raw[name].view(2, n, SSM)[i % 2]
            pair = []
            for rows, dtype, shape in zip((conv, ssm), spec.dtypes, spec.shapes, strict=True):
                view = rows.view(dtype).view(n, *shape)
                # A one-page profiling pool can otherwise collapse stride(0).
                view = view.as_strided(view.shape, (SSM // view.element_size(), *view.stride()[1:]))
                if not view[0].is_contiguous():
                    raise OscarReadinessError(f"{name}: mixed GDN requires dense per-page state")
                pair.append(view)
            states[name] = tuple(pair)
    return states
