"""One BlockPool. Only FULL token geometry changes at a request boundary.

The scheduler is single-threaded. Keep req_to_blocks, ownership, LRU, CoW,
new-page queues and GDN leases on the original managers. Never share mutable
geometry between a worker and the scheduler.
"""
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
from functools import wraps
from math import lcm
import os
from weakref import WeakSet

DEFAULT_THRESHOLD = 16 * 1024
KERNEL = 128


def mixed_length_threshold(config) -> int | None:
    """Resolve CLI and direct target configs identically on scheduler and worker.

    The CLI supplies the default threshold. Legacy raw target files with
    neither field retain their all-OSCAR behavior.
    """
    enabled = config.get("mixed_length", "mixed_length_threshold" in config)
    if type(enabled) is not bool:
        raise ValueError("mixed_length must be a boolean")
    threshold = config.get("mixed_length_threshold", DEFAULT_THRESHOLD)
    if threshold is not None and (type(threshold) is not int or threshold <= 0):
        raise ValueError("mixed_length_threshold must be a positive integer in tokens or null")
    return threshold if enabled else None


def is_native(prompt_tokens, threshold=DEFAULT_THRESHOLD):
    if prompt_tokens < 0:
        raise ValueError("negative prompt length")
    return threshold is not None and prompt_tokens < threshold


def pin_request(request, threshold=DEFAULT_THRESHOLD):
    # Called before the first hash (also for requests without APC). The salt
    # propagates down the entire chain, including Mamba and offloaded states.
    if not hasattr(request, "_oscar_native"):
        request._oscar_native = is_native(request.num_prompt_tokens, threshold)
        mode = "bf16" if request._oscar_native else "int2"
        request.cache_salt = f"oscar-mixed-v1/{mode}/{request.cache_salt or ''}"


@dataclass(frozen=True)
class Geometry:
    tokens: int
    stride: int  # distance between page starts in 128-token kernel blocks

    @classmethod
    def from_spec(cls, spec):
        layout = spec.layout
        width = 2 * spec.num_kv_heads * spec.head_size
        size = layout.ssm_bytes
        pad = layout.native_padding_bytes
        if (spec.head_size_v != spec.head_size or size % (width * KERNEL)
                or pad < size or (pad != size and (pad < 2 * size or pad % (width * KERNEL)))):
            raise ValueError("mixed FULL layout requires aligned BF16 K/V slabs")
        return cls(size // width, pad // (width * KERNEL))

    def expand(self, ids):
        import numpy as np
        return (np.asarray(ids, dtype=np.int64)[:, None] * self.stride
                + np.arange(self.tokens // KERNEL)).reshape(-1)


def native_views(state, bnsd=False):
    """Two contiguous aliases of the existing FULL owner, no history copy.

    Normally K lives in SSM and V in padding. For replicated heads, a
    larger padding slab holds [K,V] per page. Shift the V base by one K
    and skip the unused virtual blocks of both views in the block table.
    """
    import torch
    spec, n = state.spec, state.num_blocks
    Geometry.from_spec(spec)  # validate the native view before binding it
    layout = spec.layout
    s = layout.ssm_bytes
    p = layout.native_padding_bytes
    start = n * layout.conv_bytes
    if s == p:
        k, v = start, start + n * s
    else:
        k = start + n * s
        v = k + s
    shape = (spec.num_kv_heads, KERNEL) if bnsd else (KERNEL, spec.num_kv_heads)
    return tuple(state.raw.narrow(0, offset, (n - 1) * p + s).view(torch.bfloat16)
                 .view(-1, *shape, spec.head_size) for offset in (k, v))


def native_segments(state, page):
    if not 0 <= page < state.num_blocks:
        raise ValueError("native page outside pool")
    geo = Geometry.from_spec(state.spec)
    return tuple((view.data_ptr() + page * geo.stride * view.stride(0) * 2,
                  state.spec.layout.ssm_bytes) for view in state.native_kv)


def install_scheduler(scheduler):
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from .specs import OscarFullAttentionSpec

    manager = scheduler.kv_cache_manager
    coord = manager.coordinator
    changes = []
    specs = {}
    for i, group in enumerate(coord.single_type_managers):
        spec = group.kv_cache_spec
        if not isinstance(spec, OscarFullAttentionSpec):
            continue
        size = Geometry.from_spec(spec).tokens
        if scheduler.cache_config.enable_prefix_caching and (
                size % coord.hash_block_size or coord.scheduler_block_size % size):
            raise ValueError("mixed cache requires a common complete-page APC boundary")
        specs[i] = FullAttentionSpec(block_size=size, num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size, head_size_v=spec.head_size_v, dtype=spec.dtype,
            page_size_padded=spec.page_size_bytes)
        changes.extend([(group, "block_size", size), (group, "kv_cache_spec", specs[i])])
    if not specs:
        raise RuntimeError("mixed mode requires OSCAR FULL groups")
    if hasattr(coord, "attention_groups"):
        groups = [g._replace(spec=specs[g.group_ids[0]]) if g.group_ids[0] in specs else g
                  for g in coord.attention_groups]
        changes.append((coord, "attention_groups", groups))
    sizes = tuple(specs[i].block_size if i in specs else m.block_size
                  for i, m in enumerate(coord.single_type_managers))
    # The connector's local/remote tail reconciliation uses the scheduler's
    # global LCM, so keep the common boundary there. Standalone APC can use
    # every native state checkpoint (e.g. TP4: 768 instead of 2304).
    if scheduler.cache_config.enable_prefix_caching and getattr(scheduler, "connector", None) is None:
        alignment = lcm(*sizes)
        changes.append((coord, "scheduler_block_size", alignment))
        if hasattr(coord, "lcm_block_size"):
            changes.append((coord, "lcm_block_size", alignment))
        for group in coord.single_type_managers:
            for attr in ("cache_hit_alignment_tokens", "scheduler_block_size"):
                if hasattr(group, attr):
                    changes.append((group, attr, alignment))
        coord._oscar_native_apc_size = alignment
    if hasattr(coord, "group_block_sizes"):
        changes.append((coord, "group_block_sizes", sizes))
    config = copy(manager.kv_cache_config)
    config.kv_cache_groups = [replace(g, kv_cache_spec=specs[i]) if i in specs else g
                              for i, g in enumerate(config.kv_cache_groups)]
    changes.extend([(manager, "kv_cache_config", config), (coord, "kv_cache_config", config)])
    bind_geometry(scheduler, changes)


_scheduler_hooks = WeakSet()
_INHERITED = object()


def _install_hook(owner, name, wrapper):
    # Instance wrappers can hold a bound copy of a class-level stats hook.
    # Uninstall both kinds of patch, without keeping old schedulers alive.
    wrapper._oscar_binding = (owner, name, vars(owner).get(name, _INHERITED))
    setattr(owner, name, wrapper)
    _scheduler_hooks.add(wrapper)


def unregister_schedulers():
    for fn in tuple(_scheduler_hooks):
        owner, name, previous = fn._oscar_binding
        if vars(owner).get(name) is fn:
            if previous is _INHERITED:
                delattr(owner, name)
            else:
                setattr(owner, name, previous)
    _scheduler_hooks.clear()


def bind_geometry(scheduler, changes):
    """Share one BF16 scope across a standalone, all-short scheduler call.

    The v0.30 scheduler owns the request map on a single thread. Both
    schedule and async update can use a request-specific geometry, but the
    call boundary must always restore the previous one. Never carry an
    assumption about live routes from a scheduled frame to its completion.
    """
    manager = scheduler.kv_cache_manager
    original = tuple((obj, name, getattr(obj, name)) for obj, name, _ in changes)
    layouts = (original, tuple(changes))
    active = False

    @contextmanager
    def scope(native):
        nonlocal active
        previous = active
        active = native
        try:
            for obj, name, value in layouts[native]:
                setattr(obj, name, value)
            yield
        finally:
            for obj, name, value in layouts[previous]:
                setattr(obj, name, value)
            active = previous

    def bind(owner, method, arg):
        fn = getattr(owner, method, None)
        if fn is None:
            return
        lookup = method.startswith("get_computed_blocks")

        @wraps(fn)
        def routed(*args, **kwargs):
            item = args[0] if args else kwargs[arg]
            if isinstance(item, str):
                item = scheduler.requests.get(item)
            # Inherit an enclosing scope for already-retired request IDs
            # and shared empty lookup objects, which have no route marker.
            native = getattr(item, "_oscar_native", active)
            if native is None:
                native = active
            if native == active:
                result = fn(*args, **kwargs)
            else:
                # Explicit nested calls (even for a different request) must
                # always see the geometry recorded before its first hash.
                with scope(native):
                    result = fn(*args, **kwargs)
            if lookup and native and result is not None:
                # The connector may truncate a lookup after this scope.
                blocks = result[0]
                if blocks is not manager.empty_kv_cache_blocks:
                    blocks._oscar_native = True
            return result
        _install_hook(owner, method, routed)

    for name in ("get_computed_blocks", "get_computed_blocks_for_connector",
                 "allocate_slots", "cache_blocks", "estimate_cached_tokens",
                 "pop_blocks_for_free", "free"):
        bind(manager, name, "request")
    for name in ("get_block_ids_for_computed_tokens", "remove_skipped_blocks",
                 "record_blocks_for_zeroing", "get_zeroing_block_ids_in_range"):
        bind(manager, name, "request_id")
    bind(manager, "truncate_computed_blocks", "blocks")
    bind(scheduler, "_request_remaining_blocks", "request")

    def bind_step(method):
        fn = getattr(scheduler, method, None)
        if fn is None:
            return

        @wraps(fn)
        def step(*args, **kwargs):
            # Include waiting requests and inflight prefill reservations.
            # Bound this scan even if the waiting queue is arbitrarily long.
            requests = getattr(scheduler, "requests", None)
            if (not active and requests and len(requests) <= scheduler.max_num_running_reqs
                    and getattr(scheduler, "connector", None) is None
                    and all(getattr(req, "_oscar_native", False) for req in requests.values())):
                with scope(True):
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)
        _install_hook(scheduler, method, step)

    # The connector reads global LCM geometry between scoped manager calls.
    # Its reservation logic must keep the per-call behaviour.
    if (getattr(scheduler, "connector", None) is None
            and hasattr(scheduler, "max_num_running_reqs")):
        bind_step("schedule")
        bind_step("update_from_output")


def log_worker_config(runner, provider):
    """Report the loaded worker code and effective settings even in all-OSCAR mode."""
    if getattr(runner, "tp_rank", 0) != 0:
        return
    enabled = getattr(provider, "mixed_length", False)
    if enabled:
        provider._mtp_row_reports = set()
    threshold = getattr(provider, "mixed_length_threshold", DEFAULT_THRESHOLD) if enabled else None
    print(f"[oscar] MIXED_CONFIG mixed_length={enabled} "
          f"threshold={threshold} mode={'mixed' if enabled else 'all_oscar'} "
          f"config={os.environ.get('OSCAR_TARGET_CONFIG', 'default')} module={__file__}", flush=True)


class _StepRoutes:
    """One immutable row-order snapshot shared by the target and its drafts.

    The scheduler's order is not necessarily the final worker order. Resolve
    after native compaction, and check the live IDs again on every reuse.
    Never carry a snapshot across _update_states (IDs may be recycled).
    """
    __slots__ = ("ids", "selection")

    def __init__(self):
        self.ids = None
        self.selection = None

    def select(self, ids, routes):
        order = tuple(ids)
        if order != self.ids:
            flags = tuple(map(routes.__getitem__, order))
            mode = "oscar" if not any(flags) else "native" if all(flags) else "mixed"
            self.selection = (mode, flags)
            self.ids = order
        return self.selection

    def native_only(self, batch):
        # Missing target metadata, a reordered batch or dummy steps must
        # keep the full logical-slot protection in the MTP proposer.
        return (self.selection is not None and self.selection[0] == "native"
                and self.ids == tuple(batch.req_ids))


def prepare_worker(runner, provider, output):
    """Install before add_request/append_row. Keep worker state IDs physical."""
    threshold = getattr(provider, "mixed_length_threshold", DEFAULT_THRESHOLD)
    routes = provider.mixed_routes
    for rid in output.finished_req_ids:
        routes.pop(rid, None)
    for req in output.scheduled_new_reqs:
        native = req._oscar_native if hasattr(req, "_oscar_native") else is_native(req.prompt_len, threshold)
        if routes.setdefault(req.req_id, native) != native:
            raise RuntimeError("worker received a format change for a live request")
    # The native implementation consumes the existing CPU mirror. Activate
    # v0.30's rejection correction before _prepare_inputs, also on row swaps.
    cached = output.scheduled_cached_reqs
    runner._needs_seq_lens_cpu_sync = (
        any(routes[req.req_id] for req in output.scheduled_new_reqs)
        or any(routes[rid] for rid in cached.req_ids))
    provider.mixed_step = runner._oscar_mixed_step = _StepRoutes()
    # V1 MTP without offload normally has no physical zeroer. Avoid
    # walking every group's page list solely to build an unused exclusion set.
    runner._oscar_native_zero = ()
    if (output.new_block_ids_to_zero and runner._needs_seq_lens_cpu_sync
            and getattr(runner, "_oscar_zero_components", ())):
        native_ids = runner._oscar_native_zero = set()
        for req in output.scheduled_new_reqs:
            if routes[req.req_id]:
                for group in req.block_ids:
                    native_ids.update(group)
        for rid, groups in zip(cached.req_ids, cached.new_block_ids, strict=True):
            if groups and routes[rid]:
                for group in groups:
                    native_ids.update(group)
    batch = runner.input_batch
    provider.mixed_batch = batch
    for table in batch.block_table.block_tables:
        if table.is_mamba_group or getattr(table, "_oscar_mixed", False):
            continue
        spec = next(iter(provider.layers.values())).spec
        if table.logical_block_size != KERNEL or table.physical_block_size != spec.block_size:
            raise ValueError("unexpected Ascend FULL block table geometry")
        install_table(table, batch, routes, Geometry.from_spec(spec))


def install_table(table, batch, routes, geometry):
    import numpy as np

    original = table.append_row
    per_page = geometry.tokens // KERNEL
    offsets = np.arange(per_page, dtype=np.int64)

    def append_row(block_ids, row_idx):
        if not block_ids:
            return
        if not routes[batch._req_ids[row_idx]]:
            return original(block_ids, row_idx)
        start = int(table.num_blocks_per_row[row_idx])
        end = start + len(block_ids) * per_page
        # Final native page can extend past the last addressable model token.
        width = table.block_table.np.shape[1]
        if start >= width or end - width >= per_page:
            raise ValueError("native FULL kernel table overflow")
        target = table.block_table.np[row_idx, start:end]
        if len(block_ids) == 1:
            # A growing decode sequence typically appends just one page.
            np.add(offsets[:len(target)], int(block_ids[0]) * geometry.stride, out=target)
        else:
            target[:] = geometry.expand(block_ids)[:len(target)]
        table.num_blocks_per_row[row_idx] = min(width, end)

    table.append_row = append_row
    table._oscar_mixed = True
