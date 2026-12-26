"""Select a sampling strategy using a user-calibrated early probe."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

RULES = {
    "full": "Keep the adapted model.",
    "anchor": "Use the early attention lock.",
    "surface": "Preserve the mean and fine residual only at early steps.",
    "base": "Use the unadapted model.",
}


def number(v):
    if isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v < 0:
        raise ValueError("Expected a finite non-negative score")
    return float(v)


def simple(low, start, stop):
    low, start, stop = map(number, (low, start, stop))
    if start >= stop:
        raise ValueError("Require anchor_at < revert_at")
    if low < start:
        return "full"
    return "anchor" if low < stop else "base"


def threshold(rows, key, label):
    points = [(number(r[key]), r[label]) for r in rows]
    values = sorted({x for x, _ in points})
    if {y for _, y in points} != {0, 1} or len(values) < 2:
        raise ValueError(f"Need distinct values and both classes for {key}")
    pos = sum(y for _, y in points)
    neg = len(points) - pos

    def youden(t):
        return sum((neg if y else -pos) for v, y in points if v >= t)

    candidates = [x + (y - x) / 2 for x, y in zip(values, values[1:], strict=False)]
    return max(candidates, key=youden)


def fit(rows):
    """Calibrate only on labeled development adapters. No evaluation rows here."""
    if any("split" in x and x["split"] != "dev" for x in rows):
        raise ValueError("Pass only development rows")
    ids = [number(x["identity"]) for x in rows]
    if not ids:
        raise ValueError("Empty calibration input")
    mid = median(ids)
    cutoff = mid + 3 * 1.4826 * (median(abs(x - mid) for x in ids) + 1e-8)
    subset = [x for x in rows if x["drift"] == 1 and x["identity"] < cutoff]
    if len(subset) < 3 or len({x["repairable"] for x in subset}) < 2:
        subset = rows
    return {
        "low": threshold(rows, "low", "drift"),
        "identity": cutoff,
        "qkv": threshold(subset, "qkv", "repairable"),
        "context": threshold(subset, "context", "repairable"),
    }


def research(features, policy):
    keys = ("low", "identity", "qkv", "context")
    if any(k not in features or k not in policy for k in keys):
        raise ValueError("Research mode requires low, identity, qkv and context in both objects")
    low, identity, qkv, context = [number(features[k]) >= number(policy[k]) for k in keys]
    if not low:
        return "full"
    if identity:
        return "base"
    return "anchor" if qkv and context else "surface"


def decision(low, start, stop, calibration=""):
    if calibration.strip():
        payload = json.loads(calibration)
        return research({**payload["features"], "low": low}, payload["policy"])
    return simple(low, start, stop)


class Router:
    CATEGORY = "LoRA-XRay"
    FUNCTION = "choose"
    RETURN_TYPES = ("STRING", "MODEL", "BOOLEAN", "STRING")
    RETURN_NAMES = ("policy", "model", "needs_anchor_sampler", "reason")
    DESCRIPTION = "Connect policy to LoRA Anchor. Model alone only distinguishes base from adapted."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_model": ("MODEL",),
                "lora_model": ("MODEL",),
                "low": ("FLOAT", {"forceInput": True}),
                "anchor_at": ("FLOAT", {"default": 0.15, "min": 0, "step": 0.001}),
                "revert_at": ("FLOAT", {"default": 0.4, "min": 0, "step": 0.001}),
            },
            "optional": {"research_json": ("STRING", {"default": "", "multiline": True})},
        }

    def choose(self, base_model, lora_model, low, anchor_at, revert_at, research_json=""):
        name = decision(low, anchor_at, revert_at, research_json)
        return (
            name,
            base_model if name == "base" else lora_model,
            name in ("anchor", "surface"),
            RULES[name],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="operation", required=True)
    train = commands.add_parser("fit")
    train.add_argument("rows", type=Path)
    route = commands.add_parser("route")
    route.add_argument("report", type=Path)
    route.add_argument("--anchor-at", type=float, default=0.15)
    route.add_argument("--revert-at", type=float, default=0.4)
    route.add_argument("--research", type=Path)
    args = p.parse_args()
    if args.operation == "fit":
        result = fit(json.loads(args.rows.read_text()))
    else:
        report = json.loads(args.report.read_text())
        name = decision(
            report["scores"]["low"],
            args.anchor_at,
            args.revert_at,
            args.research.read_text() if args.research else "",
        )
        result = {"policy": name, "reason": RULES[name]}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
