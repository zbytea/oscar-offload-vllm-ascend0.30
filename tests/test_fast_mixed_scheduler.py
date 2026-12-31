"""Exercise geometry lifetimes at v0.30 host scheduling boundaries."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration import mixed_length
from oscar_ascend.integration.prefix_checkpoint import PrefixCheckpointPolicy, split_prefix_checkpoint
from test_mixed_gdn_capacity import engine, replay_10k_100, request


class Probe:
    """Record actual layout transitions, including restorations on exceptions."""
    _tokens = 2304

    def __init__(self):
        self.changes = []

    @property
    def tokens(self):
        return self._tokens

    @tokens.setter
    def tokens(self, tokens):
        self.changes.append(tokens)
        self._tokens = tokens


def test_10k_step_scope_preserves_every_scheduled_request_and_token_count(monkeypatch):
    bind = mixed_length.bind_geometry

    def replay(by_step):
        probe, frames = Probe(), []

        def record(scheduler, changes):
            bind(scheduler, [*changes, (probe, "tokens", 768)])
            if not by_step:
                # The control retains all per-request wrappers. Remove only
                # the two outer scopes, without changing the pool or routes.
                for name in ("schedule", "update_from_output"):
                    setattr(scheduler, name, getattr(scheduler, name).__wrapped__)

        with monkeypatch.context() as mp:
            mp.setattr(mixed_length, "bind_geometry", record)
            replay_10k_100(mp, True, frames_out=frames)
        switches = probe.changes.count(768)
        assert probe.changes == [768, 2304] * switches
        print(f"by_step={by_step} bf16_scope_entries={switches}")
        return frames, switches

    control, before = replay(False)
    optimized, after = replay(True)
    assert control == optimized
    assert 0 < after <= 2 * len(optimized) and after < before // 10


def test_real_async_steps_share_one_native_scope_and_recheck_live_requests(monkeypatch):
    probe = Probe()
    bind = mixed_length.bind_geometry

    def record(scheduler, changes):
        bind(scheduler, [*changes, (probe, "tokens", 768)])

    monkeypatch.setattr(mixed_length, "bind_geometry", record)
    with engine(monkeypatch, True) as h:
        group = h.cache.single_type_managers[0]
        short = [h.add(request(i, 3073)) for i in range(4)]
        initial = h.scheduler.schedule()
        assert len(initial.num_scheduled_tokens) == 4
        assert probe.changes == [768, 2304]
        assert group.block_size == h.cache.lcm_block_size == 2304
        h.complete(initial)
        assert probe.changes == [768, 2304] * 2
        assert all(len(group.req_to_blocks[r.request_id]) >= 4 for r in short)
        tail = h.scheduler.schedule()
        h.complete(tail)
        assert probe.changes == [768, 2304] * 4

        # A new INT2 request can arrive while a BF16 frame is in flight.
        pending = h.scheduler.schedule()
        long = h.add(request(4, 32768))
        probe.changes.clear()
        h.complete(pending, accepted=0)
        assert probe.changes == [768, 2304] * len(short)
        mixed = h.scheduler.schedule()
        assert long.request_id in mixed.num_scheduled_tokens
        assert len(group.req_to_blocks[long.request_id]) < 10
        assert group.block_size == h.cache.lcm_block_size == 2304
        h.complete(mixed)
        assert all(h.kv.get_computed_blocks(request(i + 10, 3073, salt=i))[1] == 3072
                   for i in range(4))
    # unregister() must expose the original class methods again.
    assert "schedule" not in vars(h.scheduler) and "update_from_output" not in vars(h.scheduler)
    assert "allocate_slots" not in vars(h.kv)


def test_nested_lookup_and_retired_ids_restore_the_enclosing_geometry():
    probe = Probe()
    short, long = NS(_oscar_native=True), NS(_oscar_native=False)
    empty = NS()
    manager = NS(empty_kv_cache_blocks=empty, estimate_cached_tokens=lambda request: probe.tokens,
                 get_block_ids_for_computed_tokens=lambda request_id, num_computed_tokens: probe.tokens,
                 get_computed_blocks=lambda request: (NS(), 768, 0),
                 truncate_computed_blocks=lambda blocks: probe.tokens)

    def run():
        assert probe.tokens == 768
        assert manager.estimate_cached_tokens(long) == 2304
        assert manager.estimate_cached_tokens(short) == 768
        assert manager.get_block_ids_for_computed_tokens(request_id="retired", num_computed_tokens=1) == 768
        assert manager.truncate_computed_blocks(empty) == 768
        assert not hasattr(empty, "_oscar_native")
        return manager.get_computed_blocks(short)[0]

    def fail():
        assert probe.tokens == 768
        raise ValueError("failed step")

    def third_party():
        return 3

    scheduler = NS(requests={"short": short}, schedule=run, update_from_output=fail,
                   max_num_running_reqs=2, kv_cache_manager=manager)
    mixed_length.bind_geometry(scheduler, [(probe, "tokens", 768)])
    try:
        blocks = scheduler.schedule()
        assert probe.tokens == 2304
        assert manager.truncate_computed_blocks(blocks) == 768
        with pytest.raises(ValueError, match="failed step"):
            scheduler.update_from_output()
        assert probe.tokens == 2304
        # A third-party wrapper installed later must remain in place.
        scheduler.schedule = third_party
    finally:
        plugin.unregister()
    assert scheduler.schedule is third_party
    assert scheduler.update_from_output is fail


@pytest.mark.parametrize("case", ["offload", "backlog", "uncertain", "mixed"])
def test_keep_global_geometry_between_request_calls(case):
    probe = Probe()
    short, long = NS(_oscar_native=True), NS(_oscar_native=False)
    manager = NS(allocate_slots=lambda request: probe.tokens)
    requests = {"short": short}
    if case != "offload":
        requests["other"] = {"backlog": short, "uncertain": NS(), "mixed": long}[case]

    def run():
        return (probe.tokens, manager.allocate_slots(request=short),
                manager.allocate_slots(long), probe.tokens)

    scheduler = NS(requests=requests, schedule=run, kv_cache_manager=manager,
                   connector=NS() if case == "offload" else None,
                   max_num_running_reqs=1 if case == "backlog" else 2)
    mixed_length.bind_geometry(scheduler, [(probe, "tokens", 768)])
    try:
        assert scheduler.schedule() == (2304, 768, 2304, 2304)
        assert probe.changes == [768, 2304]
    finally:
        plugin.unregister()


def test_policy_prebuilt_once_and_ordinary_decode_never_resolves_a_route():
    policy = PrefixCheckpointPolicy(2304, 768, ((2304, False),), native_alignment=768)
    short = NS(_oscar_native=True, num_prompt_tokens=3073, num_tokens=3074, num_computed_tokens=3073)
    native = policy.for_request(short)
    assert native is policy.for_request(short) and native.terminal_position(3073) == 3072
    assert policy.terminal_position(3073) == 2304
    assert replace(policy, native_alignment=None).for_request(short).alignment_tokens == 2304
    # No scheduler policy supplied here. Ordinary decode must return first.
    assert split_prefix_checkpoint(NS(), short, 4) is None
