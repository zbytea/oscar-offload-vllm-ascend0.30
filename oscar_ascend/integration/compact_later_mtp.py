"""Compact eager Qwen3.5 MTP after the first draft pass.

Ascend 0.30 llm_base_proposer.py:1663-1765 updates and consumes only B
leading rows even when the first pass used N padded input positions.
The public compile decorator honors forward_context.skip_compiled (509-513).
Keep original N for CV splitting, preserve invalid tail-slot errors on stream,
and restore the native context on every exit. No GDN or native-source edits.
D.4: remove padded dense/communication work, never restore INT2 history.
Padding-store savings overlap active-slot store and must not be counted twice.
"""
from __future__ import annotations

from dataclasses import replace

from .dummy_context import is_native_dummy_run
from .first_draft_current_only import supports_first_draft_current_only
from .metadata import OscarMetadata, slice_window_map
from .runtime_api import OscarReadinessError

_NATIVE_FALSE_FLAGS = (
    "enable_sp", "enable_sp_by_pass", "flashcomm2_enable", "shared_expert_dp_enabled",
    "lmhead_tp_enable", "embedding_tp_enable", "mlp_tp_enable", "oproj_tp_enable",
    "olora_tp_enable", "matmul_allreduce_enable", "o_shard_enable")
_RELEASE_FALSE_FLAGS = ("enable_sp", "enable_sp_by_pass", "shared_expert_dp_enabled",
                        "lmhead_tp_enable", "embedding_tp_enable", "mlp_tp_enable", "oproj_tp_enable")


def should_compact_rows(tokens, requests, *, all_rows=False):
    """Select padded eager rows; the all-row policy is hardware-unverified."""
    return (type(tokens) is int and type(requests) is int and 0 < requests <= tokens
            and ((all_rows and tokens > requests) or (tokens >= 1024 and tokens >= 8 * requests)))


def _configured_compaction(tokens, requests, provider):
    return should_compact_rows(tokens, requests, all_rows=getattr(
        provider, "config", {}).get("experimental_compact_all_later_mtp", False))


def _eager_draft_context(context):
    return (getattr(context, "is_draft_model", None) is True and
            getattr(getattr(context, "cudagraph_runtime_mode", None), "name", None) == "NONE")


def _fail(message):
    raise OscarReadinessError("compact later MTP: " + message)


def _native_facts():
    from vllm.distributed import get_dp_group, get_pp_group, get_tp_group
    from vllm_ascend import utils
    if hasattr(utils, "enable_sp_by_pass"):
        flags = {name: getattr(utils, name)() for name in _NATIVE_FALSE_FLAGS}
    else:
        # v0.30 groups dense FlashComm under enable_sp(), moves the compile
        # pass switch to AscendConfig, and selects special linear communication
        # on each instantiated projection (checked below).
        from vllm_ascend.ascend_config import get_ascend_config
        flags = {name: getattr(utils, name)() for name in _RELEASE_FALSE_FLAGS if name != "enable_sp_by_pass"}
        flags["enable_sp_by_pass"] = get_ascend_config().enable_sp_by_pass
    return flags, (get_dp_group().world_size, get_pp_group().world_size, get_tp_group().world_size)


def _validate_model(model, context, flags, groups):
    config = model.vllm_config
    if not supports_first_draft_current_only(config):
        _fail("requires ordinary eager padded nonparallel Qwen3.5 MTP with PCP/DCP=1")
    parallel = config.parallel_config
    for name in ("data_parallel_size", "pipeline_parallel_size"):
        if type(getattr(parallel, name, None)) is not int or getattr(parallel, name) != 1:
            _fail("requires DP=PP=1")
    tp = getattr(parallel, "tensor_parallel_size", None)
    if type(tp) is not int or tp <= 0 or groups != (1, 1, tp):
        _fail("native DP/PP/TP groups differ from the model configuration")
    release = flags.keys() == set(_RELEASE_FALSE_FLAGS)
    if (not release and flags.keys() != set(_NATIVE_FALSE_FLAGS)) or any(value is not False for value in flags.values()):
        _fail("SP, flashcomm, shared-expert DP and special TP paths are outside this experiment")
    if not release and (getattr(context, "flash_comm_v1_enabled", None) is not False or
                        getattr(context, "flashcomm_v2_enabled", None) is not False or
                        getattr(context, "pad_size", None) != 0):
        _fail("native forward context has communication padding or flashcomm")
    if getattr(config, "lora_config", None) is not None:
        _fail("LoRA mappings have not been audited for compact inputs")
    predictor = getattr(model, "model", None)
    if (type(model).__name__ != "Qwen3_5MTP" or
            type(predictor).__name__ != "Qwen3_5MultiTokenPredictor" or
            getattr(predictor.config, "model_type", None) != "qwen3_5_text" or
            len(predictor.layers) != 1 or predictor.layers[0].layer_type != "full_attention"):
        _fail("requires the actual dense one-FULL-layer Qwen3.5 predictor")
    # Both decorated instances must expose the pinned public bypass contract.
    for instance in (model, predictor):
        if type(getattr(instance, "do_not_compile", None)) is not bool:
            _fail("model lacks the supported compile-decorator instance contract")
    if type(getattr(context, "skip_compiled", None)) is not bool:
        _fail("forward context lacks the supported skip_compiled flag")
    layer = predictor.layers[0]
    if release and getattr(layer, "use_attn_reduce_scatter_for_moe", None) is not False:
        _fail("compact inputs require the dense decoder's ordinary TP path")
    attention = layer.self_attn.attn
    # v0.30 removed calculate_kv_scales. Its forward only quantizes Q when
    # query_quant is installed. Verify the actual layer cache dtype as well.
    scales_safe = (getattr(attention, "kv_cache_dtype", None) in ("auto", "bfloat16")
                   if release else getattr(attention, "calculate_kv_scales", None) is False)
    if (type(attention.impl).__name__ != "OscarAttentionImpl" or
            not scales_safe or
            getattr(attention, "query_quant", None) is not None):
        _fail("requires OSCAR BF16 FULL attention without token-batch scale calibration")
    for linear in (predictor.fc, layer.self_attn.qkv_proj, layer.self_attn.o_proj,
                   layer.mlp.gate_up_proj, layer.mlp.down_proj):
        if getattr(linear, "custom_op", None) is not None:
            _fail("custom linear communication is outside the audited ordinary TP path")
        method = linear.quant_method
        scheme = getattr(method, "quant_method", method)
        if type(scheme).__name__ not in {
                "AscendW8A8LinearMethod", "AscendW8A8DynamicLinearMethod", "AscendUnquantizedLinearMethod"}:
            _fail("linear quantization scheme lacks a verified per-row/fixed-scale contract")


def _tail_slot_guard(provider, slots, begin, end):
    import torch
    if slots.device.type != "npu" or slots.dtype not in (torch.int32, torch.int64):
        _fail("tail-slot guard requires the real NPU slot buffer")
    bad = _tail_slot_errors(slots, begin, end)
    empty = bad[:0]
    from .guard_diag import run_status_guard
    run_status_guard(provider.ops, "compact_later_mtp.tail",
                     [("tail_slots", bad), ("rotate", empty), ("merge", empty), ("store", empty)])


def _tail_slot_errors(slots, begin, end):
    """Ascend 0.30 fills the tail with -1. Preserve violations before slicing."""
    import torch
    return (slots[begin:end] >= 0).to(torch.int32)


def _routed_later_rows(row, n, b):
    """Verify that native FIA and its optional two partitions already use B.

    AscendMetadataBuilder slices slots at num_actual_tokens. The mixed eager
    splitter also selects only those B positions, whether the original route
    order produced slices or gather indices. Thus cutting dense model inputs
    leaves every slot, including negative discard slots, unchanged. There is
    no N-row KV writer here and no tail status kernel is needed.
    """
    index = getattr(row, "oscar_draft_index", None)
    if (type(index) is not int or index <= 0 or getattr(row, "oscar_draft_inputs", None) != n
            or getattr(row, "oscar_draft_rows", None) != b or row.num_actual_tokens != b
            or row.max_query_len != 1 or row.slot_mapping.shape != (b,)
            or row.actual_seq_lengths_q != list(range(1, b + 1))
            or hasattr(row, "oscar_compressed")):
        return False
    parts = getattr(row, "oscar_parts", None)
    if row.oscar_route == "native":
        return parts is None
    if row.oscar_route != "mixed" or not isinstance(parts, tuple) or len(parts) != 4:
        return False
    short, _, long, _ = parts
    return (isinstance(long, OscarMetadata) and long.is_draft and long.draft_index == index
            and not long.dummy_origin and not long.capture_origin and long.max_query_len == 1
            and 0 < short.num_actual_tokens < b and short.max_query_len == 1
            and short.slot_mapping.shape == (short.num_actual_tokens,)
            and long.num_reqs == long.num_input_tokens == long.num_actual_tokens == b - short.num_actual_tokens
            and long.slot_mapping.shape == (long.num_actual_tokens,))


def _report_rows(provider, row, n, b, reason=None):
    # Installed only on TP0. Shape evidence uses host integers, never device
    # reads. A skipped shape must not hide a later successful compaction.
    seen = getattr(provider, "_mtp_row_reports", None)
    if seen is None:
        return
    result = "applied" if reason is None else "kept_padded"
    key = (row.oscar_route, result)
    if key in seen:
        return
    seen.add(key)
    suffix = "" if reason is None else f" reason={reason}"
    print(f"[oscar] MTP_COMPACT route={row.oscar_route} result={result} "
          f"draft_index={row.oscar_draft_index} input_rows={n} live_rows={b}{suffix}", flush=True)


def _routed_call(original, model, args, kwargs, provider, context, row, flags, groups):
    """The v0.30 V1 runner stores _EXTRA_CTX.num_{tokens,accept_tokens}
    directly on ForwardContext. Preserve its original padded shape on exit.
    """
    import torch
    ids, hidden, positions = (kwargs.get(key) for key in ("input_ids", "hidden_states", "positions"))
    embeds = kwargs.get("inputs_embeds")
    b = getattr(context, "num_accept_tokens", None)
    n = getattr(context, "num_tokens", None)
    if (not _eager_draft_context(context) or not _configured_compaction(n, b, provider)
            or torch.compiler.is_compiling()):
        return original(model, *args, **kwargs)
    if (args or kwargs.keys() - {"input_ids", "positions", "hidden_states", "inputs_embeds"}
            or ids is None or ids.shape != (n,) or hidden is None or hidden.ndim != 2 or hidden.shape[0] != n
            or positions is None or positions.shape not in ((n,), (3, n))
            or (embeds is not None and (embeds.ndim != 2 or embeds.shape[0] != n))
            or not _routed_later_rows(row, n, b)):
        _report_rows(provider, row, n, b, "input_or_metadata_shape")
        return original(model, *args, **kwargs)
    if flags is None:
        flags, groups = _native_facts()
    try:
        _validate_model(model, context, flags, groups)
    except OscarReadinessError as error:
        # Preserve the padded path for SP, LoRA, MoE and other group layouts.
        _report_rows(provider, row, n, b, str(error))
        return original(model, *args, **kwargs)
    # Keep the exact native descriptor, including deferred FIA rejection
    # correction and both mixed children, for the attention consumer.
    result = _call_with_rows(original, model, kwargs, context, context.attn_metadata, b)
    _report_rows(provider, row, n, b)
    return result


def _compact_call(original, model, args, kwargs, provider, context, flags=None, groups=None):
    metadata = context.attn_metadata
    if (is_native_dummy_run() or getattr(context, "in_profile_run", False) or
            getattr(context, "capturing", False) or not isinstance(metadata, dict) or not metadata):
        return original(model, *args, **kwargs)
    rows = tuple(metadata.values())
    if any(hasattr(row, "oscar_route") for row in rows):
        if len(rows) != 1 or not getattr(rows[0], "oscar_draft_index", None):
            return original(model, *args, **kwargs)
        return _routed_call(original, model, args, kwargs, provider, context, rows[0], flags, groups)
    if any(not isinstance(row, OscarMetadata) for row in rows):
        _fail("expected only OSCAR FULL metadata in the draft model")
    if any(row.dummy_origin or row.capture_origin or not row.is_draft or row.draft_index == 0 for row in rows):
        return original(model, *args, **kwargs)
    ids = kwargs.get("input_ids")
    if ids is not None and not _configured_compaction(ids.shape[0], rows[0].num_actual_tokens, provider):
        return original(model, *args, **kwargs)
    if not _eager_draft_context(context):
        if ids is not None and not should_compact_rows(ids.shape[0], rows[0].num_actual_tokens):
            return original(model, *args, **kwargs)
        _fail("later compact execution requires the explicit eager draft context")
    if flags is None:
        flags, groups = _native_facts()
    try:
        _validate_model(model, context, flags, groups)
    except OscarReadinessError:
        # New short-shape policy must not reject previously supported padded modes.
        if ids is not None and not should_compact_rows(ids.shape[0], rows[0].num_actual_tokens):
            return original(model, *args, **kwargs)
        raise
    import torch
    if torch.compiler.is_compiling():
        _fail("cannot compact inputs while tracing a compiled model")
    if args or set(kwargs) - {"input_ids", "positions", "hidden_states", "inputs_embeds"}:
        _fail("only the pinned native keyword-only model invocation is supported")
    if not all(name in kwargs for name in ("input_ids", "positions", "hidden_states")):
        _fail("native draft model inputs are incomplete")
    ids, positions, hidden = (kwargs[name] for name in ("input_ids", "positions", "hidden_states"))
    n, b = ids.shape[0], rows[0].num_actual_tokens
    if (ids.ndim != 1 or type(b) is not int or not 0 < b <= n or context.num_accept_tokens != b or context.num_tokens != n
            or hidden.ndim != 2 or hidden.shape[0] != n or positions.ndim not in (1, 2)
            or positions.shape[-1] != n or (positions.ndim == 2 and positions.shape[0] != 3)):
        _fail("N/B, hidden or 1D/mRoPE positions do not match the native later-step contract")
    if b == n:
        return original(model, *args, **kwargs)
    small = {}
    for name, row in metadata.items():
        if (row.num_actual_tokens != b or row.num_reqs != b or row.max_query_len != 1
                or row.num_input_tokens != n or row.draft_index != rows[0].draft_index
                or row.query_start_loc.shape[0] != b + 1 or row.slot_mapping.shape[0] < n
                or row.cv_shape_tokens is not None):
            _fail("later metadata is not B one-query requests with N input rows")
        _tail_slot_guard(provider, row.slot_mapping, b, n)
        small[name] = replace(row, num_input_tokens=b, slot_mapping=row.slot_mapping[:b],
            seq_lens=row.seq_lens[:b], block_tables=row.block_tables[:b], cv_shape_tokens=n,
            current_only_plan=None, first_draft_current_only=False,
            window_map=slice_window_map(row, 0, b))
    return _call_with_rows(original, model, kwargs, context, small, b)


def _call_with_rows(original, model, kwargs, context, small, b):
    ids, positions, hidden = (kwargs[name] for name in ("input_ids", "positions", "hidden_states"))
    n = ids.shape[0]
    call = {**kwargs, "input_ids": ids[:b], "hidden_states": hidden[:b], "positions": positions[..., :b]}
    embeds = kwargs.get("inputs_embeds")
    if embeds is not None:
        if embeds.ndim != 2 or embeds.shape[0] != n:
            _fail("embedding rows do not match the native later-step buffer")
        call["inputs_embeds"] = embeds[:b]
    saved = {name: getattr(context, name) for name in ("attn_metadata", "num_tokens", "skip_compiled")}
    try:
        context.attn_metadata, context.num_tokens, context.skip_compiled = small, b, True
        result = original(model, **call)
        if result.ndim != 2 or result.shape != (b, hidden.shape[1]):
            _fail("dense Qwen3.5 MTP returned an unexpected hidden-state shape")
        # Native later consumers are arange(B) and hidden[:B] (1664/1756).
        # No re-expansion to N is required without SP/DP/graph gather paths.
        return result
    finally:
        for name, value in saved.items():
            setattr(context, name, value)


def compact_later_mtp_call(original, model, args, kwargs, provider):
    from vllm.forward_context import get_forward_context, is_forward_context_available
    if not is_forward_context_available():
        return original(model, *args, **kwargs)
    context = get_forward_context()
    metadata = getattr(context, "attn_metadata", None)
    if not isinstance(metadata, dict) or not metadata:
        return original(model, *args, **kwargs)
    row = next(iter(metadata.values()))
    if not getattr(row, "oscar_draft_index", None) and not all(
            isinstance(item, OscarMetadata) and item.is_draft and item.draft_index > 0
            for item in metadata.values()):
        return original(model, *args, **kwargs)
    return _compact_call(original, model, args, kwargs, provider, context)
