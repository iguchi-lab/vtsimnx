"""Summarize VTSIMNX_AIRCON_PROFILE=2 without charging a pass to multiple units."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

PRIMARY = {"onoff": 1, "early_stop": 1, "capacity": 2, "flow": 4, "humidity": 8}


def summarize(result, *, skip=0, details=False):
    """Attribute the next pass to the preceding exit within the same step."""
    metrics = result["metrics"]
    profile = metrics.get("aircon_profile", {})
    retry = result.get("timestep_retry_diagnostics", {})
    if "pass_ms" not in profile.get("columns", []):
        raise ValueError("Run with VTSIMNX_AIRCON_PROFILE=2")
    if profile["omitted"] or retry.get("omitted_event_count", 0):
        raise ValueError("Incomplete profile: omitted rows or retries")
    if not 0 <= skip < metrics["solve_timesteps"]:
        raise ValueError("Invalid warmup length")

    costs = defaultdict(list)
    groups = defaultdict(list)
    switches = defaultdict(Counter)
    trials = Counter()
    events = []
    accepted = {}
    previous = None
    step = 0

    def charge(t, cause, ms, actors=(), **extra):
        if not math.isfinite(ms) or ms < 0:
            raise ValueError("Invalid duration")
        costs[cause].append(ms)
        groups[cause, actors].append(ms)
        if details:
            events.append(dict(step_1based=t, cause=cause, ms=ms, actors=actors, **extra))

    for row in profile["rows"]:
        r = dict(zip(profile["columns"], row, strict=True))
        t = r["step_1based"]
        if t != step + (previous is None) or r["outer"] != (previous["outer"] + 1 if previous else 1):
            raise ValueError("Missing pass or step")
        step = t
        units = [dict(zip(profile["unit_columns"], u, strict=True)) for u in r["units"]]
        if t > skip:
            cause = previous["exit"] if previous else "initial"
            actors = previous["actors"] if previous else ()
            charge(t, cause, r["pass_ms"], actors, outer=r["outer"],
                   mask=previous["reason_mask"] if previous else 0)
            for u in units:
                if u["on_before"] != u["on_after"]:
                    trials[u["key"]] += 1
        if r["exit"] == "accepted":
            current = {u["key"]: u["on_after"] for u in units}
            if t > skip and t > 1:
                for key in current.keys() & accepted.keys():
                    if current[key] != accepted[key]:
                        switches[key]["start" if current[key] else "stop"] += 1
            accepted = current
            previous = None
        else:
            bit = PRIMARY.get(r["exit"], 0)
            r["actors"] = tuple(sorted(
                (u["key"], u["state_before"], u["state_after"]) for u in units
                if u["proposal_mask"] & bit
            ))
            previous = r
    if previous or step != metrics["solve_timesteps"]:
        raise ValueError("Incomplete accepted steps")

    for event in retry.get("events", []):
        t = event["timestep"]
        if t > skip:
            charge(t, "discarded:" + event.get("kind", "heating_band"),
                   event["discarded_attempt_ms"], unit=event.get("aircon"))

    def stats(samples):
        return {"count": len(samples), "ms": math.fsum(samples)}

    report = {
        "steps": step - skip,
        "initial": stats(costs.pop("initial")),
        "recomputations": {k: stats(v) for k, v in sorted(
            costs.items(), key=lambda item: -math.fsum(item[1]))},
        "groups": [dict(cause=reason, actors=actors, **stats(times))
                   for (reason, actors), times in groups.items() if reason != "initial"],
        "accepted_switches": dict(switches),
        "trial_switches": dict(trials),
    }
    if details:
        report["events"] = events
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--skip", type=int, default=0, help="warmup steps")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.result.read_bytes())
    print(json.dumps(summarize(data, skip=args.skip, details=args.details), ensure_ascii=False, indent=2))
