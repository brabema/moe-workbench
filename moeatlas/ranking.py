"""Expert importance scores and pruning suggestions (pure functions, stdlib only).

Works on routing-measurement-shaped dicts: {"layers": {"L": {"count": [...], "weight"?,
"prob"?, "reap"?, "act"?}}}. Used by routing.py (re-exported there) and the headless CLI,
which must not import routing.py (it pulls in the LM Studio worker).
Python >= 3.10.
"""

METRICS = ("reap", "freq", "weight", "act")


def scores(layer, metric):
    """Per-expert importance for one layer's stats. reap is the REAP saliency: the mean of
    gate weight x output norm over the tokens routed to the expert (0 if never routed).
    act (imatrix layers) is the mean squared expert-internal activation (ffn_down input) per
    routed token. Layers made from an imatrix have no "weight", "prob" or "reap"."""
    count = layer["count"]
    if metric == "freq":
        return [float(c) for c in count]
    if metric == "weight":
        weight = layer.get("weight")
        if weight is None:
            raise ValueError("This measurement contains no router weight data")
        return [float(w) for w in weight]
    if metric == "reap":
        reap = layer.get("reap")
        if reap is None:
            raise ValueError("This measurement contains no REAP data")
        return [r / c if c else 0.0 for r, c in zip(reap, count)]
    if metric == "act":
        act = layer.get("act")
        if act is None:
            raise ValueError("This measurement contains no activation data (act)")
        return [a / c if c else 0.0 for a, c in zip(act, count)]
    raise ValueError(f"Unknown metric: {metric}")


def ranking(layer, metric):
    """Expert ids from most to least important. Ties (e.g. never-routed experts) are broken by
    the summed router probability, then by the lower id."""
    s = scores(layer, metric)
    prob = layer.get("prob")
    if not prob or len(prob) != len(s):
        prob = [0.0] * len(s)
    return sorted(range(len(s)), key=lambda e: (-s[e], -prob[e], e))


def suggest_remove(result, metric, n_keep, expert_layers=None):
    """{layer: [expert ids to remove]} keeping the n_keep most important experts in every layer.

    expert_layers ({layer index: expert count}, e.g. from the model map) adds the expert layers
    the measurement has no data for, such as MTP / NextN blocks that llama.cpp does not run in
    normal decoding. A GGUF has one expert count for all layers, so those keep n_keep too: their
    lowest-numbered experts (the same rule as the UI)."""
    if metric not in METRICS:
        raise ValueError(f"Unknown metric: {metric}")
    out = {}
    for il, layer in result["layers"].items():
        n = len(layer["count"])
        if not 1 <= n_keep <= n:
            raise ValueError(f"The number of experts to keep must be between 1 and {n}")
        out[il] = sorted(ranking(layer, metric)[n_keep:])
    for il, n in (expert_layers or {}).items():
        if str(il) in out or int(il) in out:
            continue
        if not 1 <= n_keep <= n:
            raise ValueError(f"The number of experts to keep must be between 1 and {n}")
        out[il] = list(range(n_keep, n))
    return out
