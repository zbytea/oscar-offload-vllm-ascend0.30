"""Share two recurrent state slots per mixed TP4 page after v0.30 planning.

The native planner must finish sizing and shrinking the common pool first.
The descriptors continue to map layer names to the original 17 owners. Only
the group block tables change, before the scheduler and workers receive them.
"""

from dataclasses import replace

from .runtime_api import OscarReadinessError


def _validate(config):
    from vllm.v1.kv_cache_interface import MambaSpec

    from .specs import OscarFullAttentionSpec

    groups = config.kv_cache_groups
    if len(groups) != 4 or len(config.kv_cache_tensors) != 4 or config.num_blocks < 1:
        raise OscarReadinessError("paired GDN requires the four native v0.30 group descriptors")
    full, *states = groups
    spec = full.kv_cache_spec
    if (not isinstance(spec, OscarFullAttentionSpec) or not getattr(spec, "paired_gdn", False)
            or len(full.layer_names) != 17 or spec.metadata_block_view
            or any(g.host_resident for g in groups)):
        raise OscarReadinessError("paired GDN requires one physical 17-layer FULL group on device")

    first = states[0]
    gdn = first.kv_cache_spec
    # Compare all native flags as well as the full recurrent state spec.
    if (not isinstance(gdn, MambaSpec) or first.is_eagle_group
            or any(len(g.layer_names) != 16 or replace(g, layer_names=first.layer_names) != first
                   for g in states)):
        raise OscarReadinessError("paired GDN requires three equivalent 16-layer state groups")
    page = spec.page_size_bytes
    if (gdn.page_size_bytes != page or gdn.real_page_size_bytes * 2 != page
            or gdn.block_size != spec.native_mamba_block_size
            or gdn.mamba_cache_mode != spec.native_mamba_cache_mode):
        raise OscarReadinessError("paired GDN recurrent state geometry differs from the FULL page")

    names = [name for group in groups for name in group.layer_names]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
        raise OscarReadinessError("paired GDN requires distinct layer names")
    layer_bytes = page * config.num_blocks
    for group, desc in zip(groups, config.kv_cache_tensors, strict=True):
        # In the layer-outer v0.30 plan each group aliases owner zero first.
        # Matching names in order preserves the worker's per-owner slot index.
        if (desc.layers != group.layer_names or desc.host_resident or desc.offset != 0
                or desc.block_stride != page or desc.layer_stride != layer_bytes
                or desc.size != 17 * layer_bytes):
            raise OscarReadinessError("paired GDN requires the original layer-outer owner order")


def regroup(configs):
    """Return a common two-group GDN assignment for all participating workers."""
    if not any(getattr(group.kv_cache_spec, "paired_gdn", False)
               for config in configs for group in config.kv_cache_groups):
        return configs

    reference = configs[0]
    for config in configs:
        _validate(config)
        if (config.num_blocks != reference.num_blocks
                or config.kv_cache_groups != reference.kv_cache_groups):
            raise OscarReadinessError("paired GDN requires matching layers, groups and pool size on every rank")

    result = []
    for config in configs:
        full, left, right, extra = config.kv_cache_groups
        # Each original state group covers owners 0..15 exactly once. Split
        # the third group's second slots between the new groups, so each
        # block table addresses 24 layers and at most two slots per owner.
        groups = [
            full,
            replace(left, layer_names=left.layer_names + extra.layer_names[:8]),
            replace(right, layer_names=right.layer_names + extra.layer_names[8:]),
        ]
        # A new dataclass also drops cached group IDs from the native plan.
        result.append(replace(config, kv_cache_groups=groups))
    return result
