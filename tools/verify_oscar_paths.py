"""Paired, cache-verified vLLM 0.30 probes. See docs/VERIFY_OSCAR_PATHS.md."""

import argparse
import hashlib
import json
import math
import os
import random
import secrets
import statistics
import time
import urllib.request
from pathlib import Path


def prompts(path, length):
    if path is None:
        rng = random.Random(2026)
        return [[rng.randrange(100, 10000) for _ in range(length)]]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list) and data and type(data[0]) is int:
        data = [data]
    if not isinstance(data, list) or not data or not all(
        isinstance(row, list) and row and all(type(t) is int and t >= 0 for t in row)
        for row in data
    ):
        raise ValueError("expected a JSON array of token IDs or an array of such arrays")
    return data


def token_id(key):
    prefix = "token_id:"
    if not key.startswith(prefix) or not key[len(prefix):].isdigit():
        raise ValueError("vLLM must support return_tokens_as_token_ids")
    return int(key[len(prefix):])


def read_stream(events, prompt_len):
    """Parse (timestamp_ms, SSE bytes). Never time role-only/empty events."""
    usage = first = finish = None
    ids, scores = [], []
    for elapsed, line in events:
        if not line.startswith(b"data:"):
            continue
        body = line[5:].strip()
        if body == b"[DONE]":
            break
        msg = json.loads(body)
        if "error" in msg:
            raise ValueError(f"server error: {msg['error']}")
        if msg.get("usage"):
            usage = msg["usage"]
        for choice in msg["choices"]:
            if choice["index"] != 0:
                raise ValueError("only n=1 is supported")
            finish = choice.get("finish_reason") or finish
            lp = choice.get("logprobs")
            if not lp:
                if choice.get("text"):
                    raise ValueError("missing generated-token logprobs")
                continue
            for key, row in zip(lp["tokens"], lp["top_logprobs"], strict=True):
                if first is None:
                    first = elapsed
                tok = token_id(key)
                top = {str(token_id(t)): float(v) for t, v in row.items()}
                if str(tok) not in top or not all(math.isfinite(v) for v in top.values()):
                    raise ValueError("missing sampled token or nonfinite logprobs")
                ids.append(tok)
                scores.append(top)
    else:
        raise ValueError("truncated response without [DONE]")
    if not ids or finish not in ("stop", "length"):
        raise ValueError(f"incomplete generation, finish_reason={finish}")
    if not usage or usage.get("prompt_tokens") != prompt_len or usage.get("completion_tokens") != len(ids):
        raise ValueError("usage/token count mismatch (truncation or incomplete response)")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if type(cached) is not int or not 0 <= cached < prompt_len:
        raise ValueError("missing/invalid cached_tokens. Serve with --enable-prompt-tokens-details")
    return dict(cached=cached, ttft_ms=first, ids=ids, logprobs=scores, finish=finish)


def complete(args, prompt, salt, limit):
    # prompt_logprobs implicitly disables prefix reads on vLLM 0.30. Request
    # only generation logprobs. Token ID keys avoid lossy Unicode decoding.
    payload = dict(model=args.model, prompt=prompt, add_special_tokens=False,
                   cache_salt=salt, temperature=0, seed=0, max_tokens=limit,
                   logprobs=args.top_k, return_tokens_as_token_ids=True,
                   stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OSCAR_PROBE_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(args.base_url.rstrip("/") + "/completions",
                                     json.dumps(payload).encode(), headers)
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        events = (((time.perf_counter() - start) * 1000, line) for line in response)
        result = read_stream(events, len(prompt))
    result["elapsed_ms"] = (time.perf_counter() - start) * 1000
    return result


def sample(args, prompt, hit, send):
    # An independent namespace for every trial prevents either arm silently
    # hitting the other. Under local MTP the FULL lookup may drop a matched
    # page. Give the donor that extra page so the earlier checkpoint is real.
    salt = secrets.token_urlsafe(32)
    if hit:
        shared = hit + getattr(args, "donor_lookahead", 0)
        if shared < hit or shared >= len(prompt):
            raise ValueError("hit + donor-lookahead must leave at least one different token")
        donor = prompt[:shared] + [int(prompt[shared] == 0)]
        if send(args, donor, salt, 1)["cached"] != 0:
            raise ValueError("donor hit stale data despite fresh cache_salt")
    row = send(args, prompt, salt, args.max_tokens)
    if row["cached"] != hit:
        raise ValueError(f"requested {hit} cached tokens, observed {row['cached']}. "
                         "Check APC, checkpoint alignment, eviction and DP routing.")
    if args.prefill_budget:
        row["min_prefill_steps_for_declared_budget"] = math.ceil(
            (len(prompt) - hit) / args.prefill_budget)
    return row


def differences(a, b):
    # At the first divergent output the inputs are still identical. Later
    # positions are conditioned on different tokens and cannot be compared.
    overlap, deltas = [], []
    first_diff = None
    for i, (x, y) in enumerate(zip(a["ids"], b["ids"])):
        left, right = a["logprobs"][i], b["logprobs"][i]
        common = left.keys() & right.keys()
        overlap.append(len(common) / len(left.keys() | right.keys()))
        deltas.extend(abs(left[t] - right[t]) for t in common)
        if x != y:
            first_diff = i
            break
    if first_diff is None and len(a["ids"]) != len(b["ids"]):
        first_diff = min(len(a["ids"]), len(b["ids"]))
    return dict(equal_ids=a["ids"] == b["ids"], first_diff_zero_based=first_diff,
                matched_context_steps=len(overlap), mean_top_jaccard=statistics.mean(overlap),
                max_abs_shared_logprob_delta=max(deltas, default=None))


def compare(left, right, hit_a, hit_b):
    for k in ("prompts", "top_k", "max_tokens", "repeats"):
        if left[k] != right[k]:
            raise ValueError(f"unpaired inputs or sampling settings: {k}")

    def select(report, hit):
        rows = {(r["index"], r["repeat"]): r for r in report["rows"] if r["cached"] == hit}
        if len(rows) != len(report["prompts"]) * report["repeats"]:
            raise ValueError(f"missing paired measurements for cached={hit}")
        return rows

    a, b = select(left, hit_a), select(right, hit_b)
    if a.keys() != b.keys():
        raise ValueError("mismatched prompt/repeat indices")
    pairs = [dict(index=i, repeat=j, **differences(a[i, j], b[i, j])) for i, j in a]
    return dict(cached=[hit_a, hit_b],
                median_ttft_ms=[statistics.median(r["ttft_ms"] for r in arm.values())
                                for arm in (a, b)],
                identical_outputs=sum(p["equal_ids"] for p in pairs), count=len(pairs),
                pairs=pairs)


def record(args, send=complete):
    tokens = prompts(args.token_ids, args.length)
    hits = list(dict.fromkeys([0, *args.hits]))
    if min(hits) < 0 or max(hits) >= min(map(len, tokens)):
        raise ValueError("hits must be nonnegative and shorter than every prompt")
    lookahead = getattr(args, "donor_lookahead", 0)
    if lookahead < 0 or (max(hits) and max(hits) + lookahead >= min(map(len, tokens))):
        raise ValueError("donor-lookahead must be nonnegative and leave at least one different token")
    result = dict(model=args.model, prefill_budget=args.prefill_budget, donor_lookahead=lookahead,
                  top_k=args.top_k, max_tokens=args.max_tokens, repeats=args.repeats,
                  prompts=[dict(length=len(p), sha256=hashlib.sha256(json.dumps(p).encode()).hexdigest())
                           for p in tokens], rows=[])
    if args.warmup:
        sample(args, tokens[0], 0, send)
    for repeat in range(args.repeats):
        for index, prompt in enumerate(tokens):
            for hit in (reversed(hits) if (repeat + index) % 2 else hits):
                row = sample(args, prompt, hit, send)
                result["rows"].append(dict(index=index, repeat=repeat, **row))
                print(f"prompt={index} repeat={repeat} cached={hit} "
                      f"ttft_ms={row['ttft_ms']:.2f} generated={len(row['ids'])}")
    result["cold_vs_warm"] = [compare(result, result, 0, h) for h in hits if h]
    return result


def positive(s):
    value = int(s)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    run = commands.add_parser("record")
    run.add_argument("--model", required=True)
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--output", required=True, type=Path)
    source = run.add_mutually_exclusive_group()
    source.add_argument("--token-ids", type=Path)
    source.add_argument("--length", type=positive, default=6913, help="synthetic prompt length")
    run.add_argument("--hits", nargs="+", type=int, default=[2304, 4608],
                     help="exact cached token counts, cold always included")
    run.add_argument("--donor-lookahead", type=int, default=0,
                     help="extra shared tokens for native MTP last-page drop, e.g. 2304")
    run.add_argument("--prefill-budget", type=positive, help="declared server token budget, label only")
    run.add_argument("--max-tokens", type=positive, default=32)
    run.add_argument("--top-k", type=positive, default=5)
    run.add_argument("--repeats", type=positive, default=1)
    run.add_argument("--timeout", type=positive, default=600)
    run.add_argument("--warmup", action="store_true")
    diff = commands.add_parser("compare")
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    diff.add_argument("--hits", type=int, nargs=2, default=[0, 0], metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    try:
        if args.command == "record":
            if args.output.exists():
                raise ValueError(f"output already exists: {args.output}")
            result = record(args)
            with args.output.open("x", encoding="utf-8") as out:
                json.dump(result, out, allow_nan=False)
            print(json.dumps(result["cold_vs_warm"], indent=2))
        else:
            left, right = (json.loads(p.read_text(encoding="utf-8")) for p in (args.left, args.right))
            print(json.dumps(compare(left, right, *args.hits), indent=2))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
