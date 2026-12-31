"""Pinned v0.30 host scheduling. No kernel latency or model output is simulated."""

from collections import Counter, deque
from contextlib import contextmanager
import random
from statistics import mean
from types import SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration.mixed_length import pin_request
import test_prefix_checkpoint_lifecycle as lifecycle
from test_prefix_checkpoint_retention import _setup


# Use the lower bound of the measured TP4 budget, including the null page.
BUDGET = 775 * 17 * 817152


@contextmanager
def engine(mp, regrouped):
    pages = BUDGET // (17 * (786432 if regrouped else 817152))
    mp.setattr(plugin, "_read_target_config", lambda: {"mixed_length": True})
    mp.setattr(lifecycle, "_setup", lambda mp, _, strategy: _setup(mp, pages, strategy, layout="mixed" if regrouped else None))
    fixture = lifecycle.lifecycle.__wrapped__(mp)
    h = next(fixture)
    h.scheduler.scheduler_reserve_full_isl = True
    assert h.scheduler.connector is None
    assert len(h.leases.managers) == (2 if regrouped else 3)
    try:
        yield h
    finally:
        fixture.close()
        plugin.unregister()


def request(index, length, *, salt=None):
    r = lifecycle.LifecycleRequest(str(index), prompt=length, max_tokens=512)
    r.cache_salt = None
    pin_request(r)
    # The host fixture supplies block hashes rather than token payloads.
    namespace = index if salt is None else salt
    r.block_hashes = [(10000 * namespace + j).to_bytes(8, "big")
                      for j in range((length + 530) // 768)]
    return r


@pytest.mark.parametrize("mixed,offload", [(False, False), (False, True), (True, True)])
def test_regrouped_active_checkpoint_lifetime(monkeypatch, capsys, mixed, offload):
    """Only standalone mixed may release active prompt leases under pressure."""
    mp = monkeypatch
    mp.setattr(plugin, "_read_target_config", lambda: {"mixed_length": mixed})
    mp.setattr(lifecycle, "_setup", lambda mp, _, strategy: _setup(mp, 746, strategy, layout="mixed" if mixed else "compact"))
    if offload:
        configure = lifecycle.configure_scheduler
        bound = []

        def with_store(scheduler, cache):
            configure(scheduler, cache)
            scheduler.connector = NS(_oscar_offload=True, bind_scheduler=bound.append)
            scheduler.vllm_config.kv_transfer_config = NS(is_kv_consumer=True)
            # The host fixture has no streaming session updates.
            mp.setattr(type(scheduler).__mro__[1], "_update_request_as_session",
                       lambda *_: None, raising=False)

        mp.setattr(lifecycle, "configure_scheduler", with_store)
    fixture = lifecycle.lifecycle.__wrapped__(mp)
    try:
        h = next(fixture)
        assert "retention=active_prompt_checkpoint_v1 gdn_groups=2x24 pool_blocks=746" in capsys.readouterr().out
        assert len(h.leases.managers) == 2 and h.leases.policy.native_alignment is None
        assert "get_num_blocks_to_allocate" not in vars(h.cache)
        if offload:
            assert bound == [h.scheduler]
            native = h.leases.policy.for_request(NS(_oscar_native=True))
            assert native.terminal_position(4096) == 2304
            return
        seed = h.add(lifecycle.LifecycleRequest("seed", max_tokens=33))
        assert h.prefill(seed) == [16128, 32256, 32768]
        held = h.leases.blocks_by_request["seed"]
        assert len(held) == 2
        while not seed.is_finished():
            assert h.leases.blocks_by_request["seed"] == held
            h.complete(h.scheduler.schedule(), 1)
        assert all(b.ref_cnt == 0 for b in held)
        assert h.kv.get_computed_blocks(lifecycle.LifecycleRequest("repeat"))[1] == 32256
    finally:
        fixture.close()
        plugin.unregister()


@pytest.mark.parametrize("regrouped", [False, True])
def test_10k_100_same_budget(monkeypatch, regrouped):
    """32 clients, two frames in flight, MTP3, no shared prefixes, 9661.5 mean input."""
    replay_10k_100(monkeypatch, regrouped)


def replay_10k_100(monkeypatch, regrouped, *, frames_out=None):
    rng = random.Random(120)
    lengths = []
    for _ in range(50):
        delta = rng.randint(-350, 350)
        lengths.extend((9661 + delta, 9662 - delta))
    rng.shuffle(lengths)
    rng = random.Random(13)
    draws = [iter(rng.choices(range(4), weights=[37, 20, 16, 27], k=600)) for _ in lengths]
    with engine(monkeypatch, regrouped) as h:
        requests, frames, arrival, waiting = [], deque(), {}, {}
        running = Counter()
        for step in range(2000):
            while len(requests) < 100 and sum(not r.is_finished() for r in requests) < 32:
                i = len(requests)
                requests.append(h.add(request(i, lengths[i])))
                arrival[str(i)] = step
            if all(r.is_finished() for r in requests):
                break
            frame = h.scheduler.schedule()
            if frames_out is not None:
                frames_out.append((tuple(req.request_id for req in h.scheduler.running),
                                   tuple(frame.num_scheduled_tokens.items())))
            running[len(h.scheduler.running)] += 1
            if frame.num_scheduled_tokens:
                chunks = set()
                for key in frame.num_scheduled_tokens:
                    waiting.setdefault(key, step - arrival[key])
                    if h.scheduler.requests[key].is_prefill_chunk:
                        chunks.add(key)
                frames.append((frame, chunks))
            if len(frames) == 2 or (frames and not frame.num_scheduled_tokens):
                done, chunks = frames.popleft()
                h.complete(done, lambda key: next(draws[int(key)]), prefill_chunks=chunks)
        assert len(requests) == len(waiting) == 100
        assert all(r.is_finished() and r.num_output_tokens == 512 for r in requests)
        preempted = sum(r.num_preemptions > 0 for r in requests)
        print(f"regrouped={regrouped} steps={step} running={running.most_common(2)} "
              f"mean_wait_steps={mean(waiting.values()):.2f} preempted_requests={preempted}")
        if regrouped:
            assert max(running) == 32 and running[32] > step // 2
            assert mean(waiting.values()) < 5 and preempted == 0
        else:
            assert max(running) <= 27 and mean(waiting.values()) > 20
        assert not h.leases.blocks_by_request and not h.leases._retired
        assert h.kv.block_pool.get_num_free_blocks() == h.kv.block_pool.num_gpu_blocks - 1


def test_lease_pressure_keeps_live_hits_and_preserves_hashes(monkeypatch):
    with engine(monkeypatch, True) as h:
        for idx, length in enumerate((9662, 32768)):
            h.prefill(h.add(request(idx, length)))
        for _ in range(3):
            h.complete(h.scheduler.schedule())
        leases, pool = h.leases, h.kv.block_pool
        first, second = leases.blocks_by_request.values()
        assert all(b.ref_cnt == 1 for b in first + second)
        hashes = [b.block_hash for b in first]
        assert all(hashes)
        # Preserve the new request's not-yet-touched hits and shared pages.
        pool.touch(second)
        leases._reclaim(2, ((), first))
        assert len(leases.blocks_by_request) == 2
        pool.free_blocks(second)
        leases._reclaim(2, ((), second))
        assert set(leases.blocks_by_request) == {"1"}
        assert all(b.ref_cnt == 0 for b in first)
        assert [b.block_hash for b in first] == hashes
        # Releasing an anchor makes it evictable, but APC can still hit it.
        for idx, length in enumerate((9662, 32768)):
            hit = h.kv.get_computed_blocks(request(100 + idx, length, salt=idx))
            assert hit[1] > 0
        h.scheduler.finish_requests(["0", "1"], lifecycle.STATUS.FINISHED_ABORTED)
        assert not leases.blocks_by_request and not leases._retired
        assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1
