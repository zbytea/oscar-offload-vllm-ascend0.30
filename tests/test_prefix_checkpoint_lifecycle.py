"""Archive #37-49/#127/#128/#148: real host commit/free, not device evidence.

AST-loaded native Scheduler/AsyncScheduler, KVCacheManager, hybrid commit,
Mamba/FULL managers and BlockPool execute together. Only requests, sampled
token transport, configuration initialization and event envelopes are fixtures.
No GDN payload, NPU, graph, model quality, throughput or pressure is simulated.
"""
from collections import defaultdict, deque
import contextlib
from dataclasses import dataclass
import itertools
from types import SimpleNamespace as NS
from typing import overload
import sys

import pytest

from reference_paths import VLLM
from oscar_ascend import plugin
from test_bounded_whole_prefill_native import FixtureBase, Request, STATUS
from test_offload_native_bridge import bridge_module
from test_prefix_checkpoint_integration import configure_scheduler
from test_prefix_checkpoint_retention import _setup
from test_runtime_native import definitions


class LifecycleRequest(Request):
    def __init__(self, key, prompt=32768, max_tokens=64, changed_after=None):
        super().__init__(key, prompt=prompt)
        self.max_tokens = max_tokens
        self.skip_reading_prefix_cache = False
        self.block_hashes = [i.to_bytes(8, 'big') for i in range((prompt + max_tokens + 16) // 768)]
        if changed_after is not None:
            for i in range(changed_after // 768, len(self.block_hashes)):
                self.block_hashes[i] += key.encode()
        self._output_token_ids = self.output_token_ids = []
        self.spec_decode_metrics = self.pooling_params = None
        self.sampling_params = NS(min_tokens=0, eos_token_id=-999, stop_token_ids=[],
                                  repetition_detection=None, num_logprobs=None)
        self.resumable = False
        self.client_index = 0
        self.stop_reason = self.trace_headers = self.num_nans_in_logits = None

    def append_output_token_ids(self, token):
        self._output_token_ids.append(token)
        self._all_token_ids.append(token)
        self.num_tokens += 1
        self.num_output_tokens += 1

    def is_finished(self):
        return self.status.startswith('finished')

    def get_finished_reason(self):
        return self.status if self.is_finished() else None

    def take_events(self):
        return []

    def take_prefill_stats(self):
        return None


@pytest.fixture
def lifecycle(monkeypatch):
    plugin.unregister()
    cache, control, splitter, interface, cls = _setup(monkeypatch, 400, "control")
    managers = sys.modules['vllm.v1.core.single_type_kv_cache_manager']
    kv_types = definitions(VLLM + 'v1/core/kv_cache_manager.py',
        'prefix_lifecycle_kv_manager', {'KVCacheBlocks', 'KVCacheManager'},
        {'dataclass': dataclass, 'overload': overload, 'itertools': itertools,
         'RequestStatus': STATUS, 'cdiv': managers.cdiv, 'MambaManager': managers.MambaManager,
         'MambaSpec': interface.MambaSpec, 'AttentionSpec': interface.AttentionSpec,
         'get_kv_cache_coordinator': lambda **kwargs: cache,
         'get_kv_cache_spec_kind': lambda spec: NS(value='host_event_metadata'),
         'get_kv_cache_spec_sliding_window': lambda spec: None}, monkeypatch)
    kv = kv_types.KVCacheManager(cache.kv_cache_config, 262144, 2304, 768,
        max_in_flight_tokens=16384, use_eagle=True)
    for name in ('FINISHED_STOPPED', 'FINISHED_LENGTH_CAPPED', 'FINISHED_ABORTED'):
        monkeypatch.setattr(STATUS, name, name.lower(), raising=False)
    monkeypatch.setattr(STATUS, 'is_finished', lambda status: status.startswith('finished'), raising=False)
    helper = definitions(VLLM + 'v1/core/sched/utils.py',
        'prefix_lifecycle_stop', {'check_stop', 'remove_all'},
        {'RequestStatus': STATUS, 'contextlib': contextlib}, monkeypatch)
    scheduler_methods = ('update_from_output', '_update_request_with_output',
                         '_handle_stopped_request', '_free_request', '_free_blocks',
                         '_connector_finished', 'finish_requests', 'make_stats',
                         '_drain_deferred_frees', '_build_kv_connector_meta')
    bodies = definitions(VLLM + 'v1/core/sched/scheduler.py',
        'prefix_lifecycle_scheduler', set(),
        {'RequestStatus': STATUS, 'check_stop': helper.check_stop,
         'remove_all': helper.remove_all, 'defaultdict': defaultdict,
         'EngineCoreOutput': NS, 'EngineCoreOutputs': NS}, monkeypatch,
        methods=[('Scheduler', name) for name in scheduler_methods])
    base = cls.__mro__[1]
    base._mamba_block_aligned_split = splitter
    for name in scheduler_methods:
        setattr(base, name, getattr(bodies, name))

    def initialized(self):
        FixtureBase.__init__(self)
        self.kv_cache_manager = kv
        self.cache_config = control.cache_config
        configure_scheduler(self, cache)
        self.is_mm_encoder_only = self.return_sampling_mask = False
        self.grammar_compile_error_reqs = set()
        self.perf_metrics = self.finished_req_ids_dict = None
        self.structured_output_manager = NS(accept_tokens=lambda request, tokens: True)
        self.make_spec_decoding_stats = lambda *args, **kwargs: None

    base.__init__ = initialized
    plugin._patch_prefix_checkpoint_scheduler(NS(Scheduler=base))
    scheduler = cls()
    leases = cache._oscar_prefix_checkpoint_leases

    def add(request):
        scheduler.waiting.add_request(request)
        scheduler.requests[request.request_id] = request
        return request

    def complete(frame, accepted=3, *, prefill_chunks=None):
        keys = list(frame.num_scheduled_tokens)
        sampled = []
        for key in keys:
            request = scheduler.requests.get(key)
            if request is None or (request.is_prefill_chunk if prefill_chunks is None else key in prefill_chunks):
                sampled.append([])
            else:
                drafts = frame.scheduled_spec_decode_tokens.get(key, ())
                count = accepted(key) if callable(accepted) else accepted
                sampled.append([777] * (1 + min(count, len(drafts))))
        frame.num_invalid_spec_tokens = 0
        runner = NS(sampled_token_ids=sampled, logprobs=None, prompt_logprobs_dict={},
            pooler_output=None, num_nans_in_logits=None, kv_connector_output=None, ec_connector_output=None,
            cudagraph_stats=None, routed_experts=None, req_ids=keys,
            req_id_to_index={key: i for i, key in enumerate(keys)})
        return scheduler.update_from_output(frame, runner)

    def prefill(request):
        endpoints = []
        while request.num_computed_tokens < request.num_prompt_tokens:
            frame = scheduler.schedule()
            assert request.request_id in frame.num_scheduled_tokens
            endpoints.append(request.num_computed_tokens)
            complete(frame)
        return endpoints

    yield NS(scheduler=scheduler, kv=kv, cache=cache, leases=leases, add=add,
             complete=complete, prefill=prefill)
    plugin.unregister()


@pytest.mark.parametrize('accepted', [0, 3])
def test_real_async_commit_decode_finish_and_repeat_lookup(lifecycle, accepted):
    h = lifecycle
    request = h.add(LifecycleRequest('seed', max_tokens=33))
    assert h.prefill(request) == [16128, 32256, 32768]
    blocks = h.leases.blocks_by_request['seed']
    assert len(blocks) == 3 and all(block.ref_cnt >= 1 for block in blocks)
    assert [m.block_size for m in h.cache.single_type_managers] == [2304, 768, 768, 768]
    while not request.is_finished():
        frames = [h.scheduler.schedule(), h.scheduler.schedule()]
        assert request.num_output_placeholders == 8
        for frame in frames:
            h.complete(frame, accepted)
        if not request.is_finished():
            assert h.leases.blocks_by_request['seed'] == blocks
    assert request.num_output_tokens == 33
    assert not h.leases.blocks_by_request
    assert all(block.ref_cnt == 0 for block in blocks)
    repeat = LifecycleRequest('repeat')
    assert h.kv.get_computed_blocks(repeat)[1] == 32256


@pytest.mark.parametrize('operation', ['abort', 'preempt', 'reset'])
def test_native_release_paths_drop_leases_and_pending_outputs_cannot_repin(lifecycle, operation):
    h = lifecycle
    request = h.add(LifecycleRequest('active'))
    h.prefill(request)
    blocks = h.leases.blocks_by_request['active']
    pending = h.scheduler.schedule()
    assert request.num_output_placeholders == 4
    if operation == 'abort':
        h.scheduler.finish_requests('active', STATUS.FINISHED_ABORTED)
    elif operation == 'preempt':
        h.scheduler.running.remove(request)
        h.scheduler._preempt_request(request, 0.)
    else:
        assert h.scheduler.reset_prefix_cache() is False
        assert h.scheduler.reset_prefix_cache(reset_running_requests=True) is True
    assert not h.leases.blocks_by_request
    assert all(block.ref_cnt == 0 for block in blocks)
    h.complete(pending)
    assert not h.leases.blocks_by_request
    if operation == 'reset':
        assert h.kv.get_computed_blocks(LifecycleRequest('repeat'))[1] == 0


@pytest.mark.parametrize('changed_after,hit', [(None, 32256), (16128, 16128), (13824, 0)])
def test_real_full_and_partial_prefix_admission_acquires_only_own_terminal(lifecycle, changed_after, hit):
    h = lifecycle
    seed = h.add(LifecycleRequest('seed', max_tokens=1))
    h.prefill(seed)
    fork = LifecycleRequest('fork', changed_after=changed_after)
    # Standalone Ascend accepts the first 16128-token anchor with MTP.
    # An earlier divergence has no retained GDN state for a partial hit.
    assert h.kv.get_computed_blocks(fork)[1] == hit
    h.add(fork)
    frame = h.scheduler.schedule()
    assert frame.scheduled_new_reqs[0].num_computed_tokens == hit
    h.complete(frame)
    h.prefill(fork)
    assert len(h.leases.blocks_by_request['fork']) == 3
    h.scheduler.finish_requests('fork', STATUS.FINISHED_ABORTED)
    assert not h.leases.blocks_by_request


def test_unregister_releases_live_leases_before_restoring_native_hooks(lifecycle):
    h = lifecycle
    request = h.add(LifecycleRequest('active'))
    h.prefill(request)
    blocks = h.leases.blocks_by_request['active']
    assert h.leases in plugin._prefix_checkpoint_leases
    before = [block.ref_cnt for block in blocks]
    plugin.unregister()
    assert not h.leases.blocks_by_request
    assert [block.ref_cnt for block in blocks] == [count - 1 for count in before]
    h.kv.free(request)
    assert all(block.ref_cnt == 0 for block in blocks)


def test_last_gdn_hash_mismatch_cannot_acquire_a_partial_lease(lifecycle, monkeypatch):
    h = lifecycle
    request = h.add(LifecycleRequest('forming'))
    h.complete(h.scheduler.schedule())
    frame = h.scheduler.schedule()
    assert request.num_computed_tokens == 32256
    blocks = h.leases.blocks_by_request['forming']
    h.leases.release('forming')
    # At this exact scheduling boundary each native request table still owns
    # its just-published terminal. Corrupt only the final group's identity.
    assert all(manager.req_to_blocks['forming'][41] is block
               for manager, block in zip(h.leases.managers, blocks))
    monkeypatch.setattr(blocks[-1], '_block_hash', blocks[-1].block_hash + b'wrong-group')
    before = [block.ref_cnt for block in blocks]
    touches = []
    original_touch = h.cache.block_pool.touch

    def tracked_touch(selected):
        touches.append(tuple(selected))
        return original_touch(selected)

    monkeypatch.setattr(h.cache.block_pool, 'touch', tracked_touch)
    h.leases.observe(request, request.num_computed_tokens)
    assert touches == [] and not h.leases.blocks_by_request
    assert [block.ref_cnt for block in blocks] == before
    assert frame.num_scheduled_tokens['forming'] == 16128


def test_two_active_prefix_forks_own_independent_leases_on_the_same_gdn_pages(lifecycle):
    h = lifecycle
    seed = h.add(LifecycleRequest('seed'))
    h.prefill(seed)
    shared = h.leases.blocks_by_request['seed']
    fork = h.add(LifecycleRequest('fork'))
    h.prefill(fork)
    assert h.leases.blocks_by_request['fork'] == shared
    before = [block.ref_cnt for block in shared]
    assert all(count >= 2 for count in before)
    # Repeated async publication must not add another reference for this owner.
    h.leases.observe(fork, fork.num_computed_tokens)
    assert [block.ref_cnt for block in shared] == before
    h.scheduler.finish_requests('seed', STATUS.FINISHED_ABORTED)
    assert [block.ref_cnt for block in shared] == [count - 1 for count in before]
    assert set(h.leases.blocks_by_request) == {'fork'}
    h.scheduler.finish_requests('fork', STATUS.FINISHED_ABORTED)
    assert all(block.ref_cnt == 0 for block in shared)
    assert not h.leases.blocks_by_request


def test_same_step_gdn_checkpoint_waits_for_next_admission(lifecycle):
    h = lifecycle
    seed = h.add(LifecycleRequest("seed", prompt=5000))
    fork = h.add(LifecycleRequest("fork", prompt=5000))
    first = h.scheduler.schedule()
    # The 16K budget can accommodate both prompts. A GDN state *published*
    # this step is not yet ready to serve as a fork's initial state.
    assert first.num_scheduled_tokens == {"seed": 4608}
    assert h.kv.get_computed_blocks(fork)[1] == 4608
    assert fork.status == STATUS.WAITING
    h.complete(first)
    second = h.scheduler.schedule()
    assert second.num_scheduled_tokens == {"seed": 392, "fork": 392}
    assert second.scheduled_new_reqs[0].num_computed_tokens == 4608
    h.complete(second)
    assert h.leases.blocks_by_request[seed.request_id] == h.leases.blocks_by_request[fork.request_id]
    h.scheduler.finish_requests(["seed", "fork"], STATUS.FINISHED_ABORTED)
    assert not h.leases.blocks_by_request


def test_abort_during_overlapping_steps_releases_checkpoint_at_last_fence(lifecycle):
    h = lifecycle
    scheduler = h.scheduler
    # Exercise the release mode used when an asynchronous KV consumer can
    # reuse pages while an earlier worker step is still writing to them.
    scheduler.defer_block_free = True
    scheduler.deferred_frees = deque()
    scheduler.sched_step_seq = scheduler.processed_step_seq = 0
    request = h.add(LifecycleRequest("overlap"))
    h.prefill(request)
    blocks = h.leases.blocks_by_request["overlap"]
    first, last = scheduler.schedule(), scheduler.schedule()
    scheduler.finish_requests("overlap", STATUS.FINISHED_ABORTED)
    assert not h.leases.blocks_by_request
    assert len(scheduler.deferred_frees) == 1
    assert scheduler.deferred_frees[0][0] == scheduler.sched_step_seq
    h.complete(first)
    assert all(block.ref_cnt > 0 for block in blocks)
    h.complete(last)
    assert not scheduler.deferred_frees
    assert all(block.ref_cnt == 0 for block in blocks)
    assert h.cache.block_pool.get_num_free_blocks() == h.cache.kv_cache_config.num_blocks - 1


@pytest.mark.parametrize("prompt,native", [(16383, True), (16500, False)])
def test_running_twins_publish_one_tp4_checkpoint(lifecycle, bridge_module, monkeypatch, tmp_path,
                                                  prompt, native):
    import test_offload_pc_and_ssd_fixes as offload
    from oscar_ascend.integration.mixed_length import install_scheduler, pin_request

    # Use the isolated connector import and the same rank-major receipt
    # aggregation as the connector tests. Bind it to the native scheduler.
    monkeypatch.setattr(offload, "_load_connector_module", lambda: bridge_module)
    store = offload._DirStoreBackedMemory(tmp_path)
    _, connector, _, _, _, publish = offload.TestOffloadPCAndSSDFixes()._build_scheduler_connector(
        store, world_size=4)
    scheduler = lifecycle.scheduler
    scheduler.parallel_config.tensor_parallel_size = 4
    scheduler.scheduler_config.long_prefill_token_threshold = 768
    scheduler.vllm_config.kv_transfer_config = NS(is_kv_consumer=True, is_kv_producer=True)
    scheduler.connector = connector
    scheduler.connector_prefix_cache_stats = None
    monkeypatch.setitem(scheduler.schedule.__func__.__globals__, "KVConnectorBlockState", NS)
    connector.geometry[0]["native_block_size"] = 768
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_kv_connector_stats = lambda: None
    connector.take_events = lambda: ()
    connector.scheduler_state = None
    connector.bind_scheduler(scheduler)
    install_scheduler(scheduler)
    for rid in ("a", "b"):
        request = LifecycleRequest(rid, prompt=prompt)
        request.cache_salt = None
        pin_request(request)
        request.block_hashes = offload._make_block_hashes(request.cache_salt.encode(), prompt // 768)
        lifecycle.add(request)

    # The first 768 tokens do not publish a joint 2304-token checkpoint.
    # Both requests enter the batch before the GDN same-step barrier applies.
    for end in range(768, 16129, 768):
        frame = scheduler.schedule()
        assert frame.num_scheduled_tokens == {"a": 768, "b": 768}
        meta = frame.kv_connector_metadata
        if end < 16128:
            assert not meta.prefixes
        lifecycle.complete(frame)
        connector.scheduler_state.after_output(frame)

    plan, = meta.prefixes
    assert (plan.request_id, plan.committed_tokens, plan.native) == ("a", 16128, native)
    assert plan.generation == meta.generations["a"] != meta.generations["b"]
    publish(meta)
    assert len(store.manifests) == 1
    assert not connector._prefix_publications
