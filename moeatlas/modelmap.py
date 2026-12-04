"""Normalize GGUF / safetensors tensor lists into one model map.

Categories: experts, shared, router, attention, dense_ffn, embed, norm, vision, other.
"""
import re
from collections import Counter

CATS = ["experts", "shared", "router", "attention", "dense_ffn", "embed", "norm", "vision", "other"]

# Main decoder stack of HF checkpoints. Anchored on purpose: "mtp.layers.N", "talker.model.layers.N"
# or "audio_tower.layers.N" are separate stacks and must not be merged into main layer N.
_ST_LAYER = re.compile(
    r"^(?:(?:model\.(?:language_model\.(?:model\.)?|decoder\.|text_model\.)?|language_model\.(?:model\.)?"
    r"|thinker\.model\.|backbone\.|transformer\.|decoder\.)?layers|transformer\.blocks)\.(\d+)\.")
_ST_ANY_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
# Separate MTP stacks (Qwen3-Next / Qwen3.5 "mtp.layers.N", MiMo "model.mtp_layers.N", ERNIE "mtp_block.N").
_ST_MTP = re.compile(r"^(?:model\.)?(?:mtp\.layers|mtp_layers|mtp_block)\.(\d+)\.")
# MTP tensors outside the per-layer blocks (mtp.fc, mtp.norm, mtp_emb_norm...): part of the MTP module.
_ST_MTP_MISC = re.compile(r"^(?:model\.)?mtp[._]")
# Non-text towers of omni models (Qwen3-Omni talker / code2wav, audio encoders).
_ST_SIDE = re.compile(r"^(?:model\.|thinker\.)?(?:talker|code2wav|token2wav|audio_tower|audio_model|audio_encoder)\.")
_ST_EXPERT = re.compile(r"\.experts\.(\d+)\.")
# Fused experts without an index (leading dim = n_experts): gpt-oss, Qwen3.5-MoE, Llama-4, Granite.
_ST_FUSED = re.compile(r"\.experts\.|\.block_sparse_moe\.(?:input|output)_linear\.")
_ST_ROUTER = re.compile(
    r"\.(?:mlp|block_sparse_moe|feed_forward|moe|ffn|mixer)\.(?:gate|router)(?:\.wg|\.layer|\.classifier)?"
    r"\.(?:weight|bias|e_score_correction_bias)$")
_GG_LAYER = re.compile(r"^blk\.(\d+)\.")
# Pre-2024 llama.cpp GGUFs store one tensor per expert: blk.N.ffn_gate.E.weight.
_GG_LEGACY_EXPERT = re.compile(r"^blk\.\d+\.ffn_(?:gate|up|down)\.(\d+)\.(?:weight|bias)$")

# Quantization side tensors (scales, zero points, shapes): stored bytes, but no model params.
_AUX_SUFFIX = ("_scale_inv", "_scale", "_scales", "_scale_2", ".weight_shape", "_zero_point",
               ".qzeros", ".scales", ".g_idx", ".absmax", ".quant_map", ".nested_absmax",
               ".nested_quant_map", ".SCB", ".weight_format")
_MAX_EXPERTS = 4096
_INT_BITS = {"I64": 64, "U64": 64, "I32": 32, "U32": 32, "I16": 16, "U16": 16, "I8": 8, "U8": 8}

_KEYS = {
    "n_experts": ("n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", "num_routed_experts"),
    "top_k": ("num_experts_per_tok", "moe_topk", "num_selected_experts", "moe_k", "moe_top_k",
              "experts_per_token", "num_experts_per_token"),
    "n_shared": ("n_shared_experts", "num_shared_experts", "moe_num_shared_experts", "num_shared_expert"),
    "mtp_layers": ("num_nextn_predict_layers", "mtp_num_layers", "mtp_num_hidden_layers"),
}


def _is_scale(name):
    """True for safetensors quantization side tensors (counted in bytes, not in params)."""
    return name.endswith(_AUX_SUFFIX) or ".quant_state." in name


def _is_scale_gguf(name):
    return name.endswith("_scale_inv") or name.endswith(".weight_scale") or name.endswith("_scale")


def _is_vision_st(low):
    return (low.startswith(("visual.", "vision", "model.visual", "model.vision")) or ".visual." in low
            or "vision_tower" in low)


def classify_st(name):
    """Return (main-stack layer or None, category, expert id or None) for HF safetensors names."""
    low = name.lower()
    if _is_vision_st(low):
        return None, "vision", None
    m = _ST_LAYER.match(name)
    layer = int(m.group(1)) if m else None
    if ".shared_expert" in low or ".shared_mlp." in low:
        return layer, "shared", None
    e = _ST_EXPERT.search(name)
    if e:
        return layer, "experts", int(e.group(1))
    if _ST_ROUTER.search(name) or ".router." in low or low.endswith("e_score_correction_bias"):
        return layer, "router", None
    if _ST_FUSED.search(name):
        return layer, "experts", None
    if (".self_attn." in low or ".attention." in low or ".linear_attn." in low or ".indexer" in low
            or ".norm_attn_norm.attn." in low):
        return layer, "attention", None
    if ".mlp." in low or ".feed_forward." in low or ".block_sparse_moe." in low or ".ffn." in low:
        return layer, "dense_ffn", None
    if "norm" in low:
        return layer, "norm", None
    if ("embed_tokens" in low or low.startswith(("lm_head", "transformer.wte.")) or ".lm_head." in low
            or "shared_head.head" in low):
        return layer, "embed", None
    return layer, "other", None


def classify_gguf(name):
    m = _GG_LAYER.match(name)
    layer = int(m.group(1)) if m else None
    low = name.lower()
    if low.startswith(("v.", "mm.", "clip.")):
        return None, "vision", None
    if "_exps" in low and ".ffn_norm_exps" not in low:
        return layer, "experts", None
    if "_shexp" in low:
        return layer, "shared", None
    if "ffn_gate_inp" in low or "exp_probs_b" in low:
        return layer, "router", None
    e = _GG_LEGACY_EXPERT.match(name)
    if e:
        return layer, "experts", int(e.group(1))
    if "norm" in low:
        return layer, "norm", None
    if ".attn_" in low or ".indexer." in low or "ssm_" in low:
        return layer, "attention", None
    if ".ffn_" in low:
        return layer, "dense_ffn", None
    if name.startswith(("token_embd", "output.")) or ".nextn.embed_tokens" in low or ".nextn.shared_head_head" in low:
        return layer, "embed", None
    return layer, "other", None


def _empty():
    return {c: {"params": 0, "bytes": 0} for c in CATS}


def _int(v):
    """Config value -> int or None (bools and non-numbers are ignored)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return int(v)


def _scalar(v):
    """Per-layer list values (Hunyuan moe_topk etc.) -> one number: the common value, else the max."""
    if isinstance(v, (list, tuple)):
        nums = [x for x in (_int(i) for i in v) if x is not None]
        if not nums:
            return None
        return nums[0] if len(set(nums)) == 1 else max(nums)
    return v


def _hf_sections(config):
    """Config dicts to search, most specific first (text/LLM sub-config, DBRX ffn_config, top level)."""
    config = config if isinstance(config, dict) else {}
    thinker = config.get("thinker_config")
    c = (config.get("text_config") or (thinker.get("text_config") if isinstance(thinker, dict) else None)
         or config.get("llm_config") or config.get("language_config") or config)
    if not isinstance(c, dict):
        c = config
    out = [c]
    if isinstance(c.get("ffn_config"), dict):
        out.append(c["ffn_config"])
    if c is not config:
        out.append(config)
    return out


def _hf_get(config, *keys):
    for sec in _hf_sections(config):
        for k in keys:
            if sec.get(k) is not None:
                return sec[k]
    return None


def _cfg_from_hf(config):
    config = config if isinstance(config, dict) else {}
    c = _hf_sections(config)[0]
    arch = (config.get("architectures") or [config.get("model_type")])[0]
    model_type = c.get("model_type") or config.get("model_type")
    is_dbrx = model_type == "dbrx" or arch in ("DbrxForCausalLM", "DbrxModel")

    def g(*keys, dbrx_key=None):
        if is_dbrx and dbrx_key is not None:
            keys += (dbrx_key,)
        return _scalar(_hf_get(config, *keys))

    n_shared = g(*_KEYS["n_shared"])
    if n_shared is None and g("shared_expert_intermediate_size"):
        n_shared = 1
    return {
        "arch": arch,
        "model_type": model_type,
        "hidden_size": g("hidden_size", dbrx_key="d_model"),
        "n_layers": g("num_hidden_layers", dbrx_key="n_layers"),
        "n_experts": _int(g(*_KEYS["n_experts"])),
        "top_k": _int(g(*_KEYS["top_k"])),
        "n_shared": n_shared,
        "expert_ffn": g("moe_intermediate_size", dbrx_key="ffn_hidden_size"),
        "dense_ffn": g("intermediate_size"),
        "first_dense": g("first_k_dense_replace"),
        "vocab": g("vocab_size"),
        "context": g("max_position_embeddings", dbrx_key="max_seq_len"),
        "mtp_layers": g(*_KEYS["mtp_layers"]) or 0,
    }


_IMATRIX_KEYS = (("file", "file", str), ("dataset", "dataset", str),
                 ("chunks", "chunks_count", int), ("entries", "entries_count", int))


def _imatrix_info(meta):
    """{"file", "dataset", "chunks", "entries"} from quantize.imatrix.* (None when absent)."""
    out, found = {}, False
    for k, src, kind in _IMATRIX_KEYS:
        v = meta.get(f"quantize.imatrix.{src}")
        if kind is int:
            v = v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None
        else:
            v = v[:300] if isinstance(v, str) and v.strip() else None
        out[k] = v
        found = found or v is not None
    return out if found else None


def _cfg_from_gguf(meta):
    arch = meta.get("general.architecture", "?")
    g = lambda k: meta.get(f"{arch}.{k}")
    n_blocks = g("block_count")
    mtp = g("nextn_predict_layers") or 0
    cfg = {
        "arch": arch, "model_type": arch, "name": meta.get("general.name"),
        "hidden_size": g("embedding_length"),
        "n_layers": (n_blocks - mtp) if n_blocks is not None else None,
        "n_experts": g("expert_count"), "top_k": g("expert_used_count"),
        "n_shared": g("expert_shared_count"), "expert_ffn": g("expert_feed_forward_length"),
        "dense_ffn": g("feed_forward_length"), "first_dense": g("leading_dense_block_count"), "expert_groups": g("expert_group_count"),
        "experts_per_group": g("experts_per_group"),
        "vocab": g("vocab_size") or (meta.get("tokenizer.ggml.tokens") or {}).get("len"),
        "context": g("context_length"), "mtp_layers": mtp,
        "size_label": meta.get("general.size_label"), "file_type": meta.get("general.file_type"),
    }
    imx = _imatrix_info(meta)
    if imx is not None:
        cfg["imatrix"] = imx  # the quantizer's importance matrix (the UI can load it)
    return cfg


def _quant(config):
    """Packing info from config['quantization_config'] (or the older 'compression_config')."""
    qc = None
    for sec in reversed(_hf_sections(config)):  # top level first
        qc = sec.get("quantization_config") or sec.get("compression_config")
        if isinstance(qc, dict):
            break
    if not isinstance(qc, dict):
        return {}
    low = lambda v: str(v or "").lower()
    method, algo, fmt = low(qc.get("quant_method")), low(qc.get("quant_algo")), low(qc.get("format"))
    bits = _int(qc.get("bits")) or _int(qc.get("w_bit")) or _int(qc.get("num_bits"))
    groups = qc.get("config_groups")
    for grp in (groups.values() if isinstance(groups, dict) else []):
        w = grp.get("weights") if isinstance(grp, dict) else None
        if isinstance(w, dict) and not bits:
            bits = _int(w.get("num_bits"))
            fmt = fmt or low(grp.get("format"))
    fp4 = "fp4" in method or "fp4" in algo or "fp4" in fmt
    bnb4 = method == "bitsandbytes" and bool(qc.get("load_in_4bit") or qc.get("_load_in_4bit"))
    return {"method": method, "bits": bits if bits and bits > 0 else None, "fp4": fp4, "bnb4": bnb4}


def _st_params(t, q, names):
    """Logical parameter count of a safetensors tensor; packed sub-byte formats are unpacked."""
    name, dt, n = t["name"], t["dtype"], t["numel"]
    if _is_scale(name):
        return 0
    if name.endswith("_blocks") and dt == "U8":
        return n * 2  # MXFP4 (gpt-oss): two FP4 values per byte, the *_scales sit beside it
    if name.endswith((".weight_packed", ".qweight")) and dt in _INT_BITS:
        # compressed-tensors pack-quantized / GPTQ / AWQ: num_bits-wide values packed in ints
        return n * max(1, _INT_BITS[dt] // (q.get("bits") or 4))
    if dt == "U8" and name.endswith(".weight") and (q.get("fp4") or q.get("bnb4") or name + "_scale" in names):
        return n * 2  # NVFP4 (ModelOpt) or bitsandbytes 4-bit: two values per byte
    return n


def _st_placer(names, n_main):
    """Return place(name) -> (layer index or None, stack) for names classify_st left without a layer.

    stack is "main", "mtp" (separate MTP stack, put after the main layers) or "side" (another
    tower such as talker / audio: kept global and out of the active count).
    """
    main = [int(m.group(1)) for m in map(_ST_LAYER.match, names) if m]
    alt = None
    if not main:
        # Unknown prefix: treat the biggest "<prefix>layers.N." stack as the main one.
        stacks = {}
        for n in names:
            m = _ST_ANY_LAYER.search(n)
            if m and not _ST_MTP.match(n) and not _ST_SIDE.match(n) and not _is_vision_st(n.lower()):
                stacks.setdefault(n[:m.start(1)], []).append(int(m.group(1)))
        if stacks:
            alt = max(stacks, key=lambda k: len(stacks[k]))
            main = stacks[alt]
    base = n_main if isinstance(n_main, int) else (max(main) + 1 if main else 0)

    def place(name):
        m = _ST_MTP.match(name)
        if m:
            return base + int(m.group(1)), "mtp"
        if _ST_MTP_MISC.match(name):
            return base, "mtp"
        if _ST_SIDE.match(name):
            return None, "side"
        m = _ST_ANY_LAYER.search(name)
        if m:
            if alt is not None and name[:m.start(1)] == alt:
                return int(m.group(1)), "main"
            return None, "side"
        return None, "main"
    return place


def build(fmt, tensors, config=None, meta=None, files=None, source=""):
    st = fmt == "safetensors"
    cfg = _cfg_from_hf(config or {}) if st else _cfg_from_gguf(meta or {})
    if not st and any(_GG_LEGACY_EXPERT.match(t["name"]) for t in tensors):
        cfg["legacy_experts"] = True  # one tensor per expert: copy only, pruning unsupported
    classify = classify_st if st else classify_gguf
    n_main = cfg.get("n_layers")
    if st:
        names = [t["name"] for t in tensors]
        place = _st_placer(names, n_main)
        q = _quant(config or {})
        name_set = set(names)
        raw_k = _hf_get(config or {}, *_KEYS["top_k"])
        per_layer_k = [_int(x) for x in raw_k] if isinstance(raw_k, (list, tuple)) else None
    else:
        per_layer_k = None
    layers = {}
    mtp_idx = set()
    glob = {"tensors": [], "by_cat": _empty()}
    glob_active = 0
    totals = _empty()
    for t in tensors:
        layer, cat, eid = classify(t["name"])
        side = False
        if st:
            params = _st_params(t, q, name_set)
            if layer is None and cat != "vision":
                layer, stack = place(t["name"])
                side = stack == "side"
                if stack == "mtp":
                    mtp_idx.add(layer)
        else:
            params = 0 if _is_scale_gguf(t["name"]) else t["numel"]
        rec = {"name": t["name"], "cat": cat, "dtype": t["dtype"], "shape": t["shape"],
               "params": params, "bytes": t["nbytes"] or 0, "file": t.get("file"), "offset": t["offset"]}
        totals[cat]["params"] += params
        totals[cat]["bytes"] += rec["bytes"]
        if layer is None:
            glob["tensors"].append(rec)
            glob["by_cat"][cat]["params"] += params
            glob["by_cat"][cat]["bytes"] += rec["bytes"]
            if not side and cat in ("embed", "norm", "other"):
                glob_active += params
            continue
        L = layers.setdefault(layer, {"index": layer, "by_cat": _empty(), "tensors": [], "experts": {}})
        L["tensors"].append(rec)
        L["by_cat"][cat]["params"] += params
        L["by_cat"][cat]["bytes"] += rec["bytes"]
        if cat == "experts":
            if eid is not None:
                ex = L["experts"].setdefault(eid, {"id": eid, "params": 0, "bytes": 0, "ranges": []})
                ex["params"] += params
                ex["bytes"] += rec["bytes"]
                ex["ranges"].append([rec["file"], rec["offset"], rec["bytes"], t["name"]])
            else:
                L.setdefault("fused", []).append(rec)

    cfg_e = _int(cfg.get("n_experts"))
    out_layers = []
    for idx in sorted(layers):
        L = layers[idx]
        fused = L.pop("fused", None)
        if fused:
            # Expert dim is outermost in memory: shape[0] in safetensors (C order), ne[-1] in GGUF.
            dims = Counter(r["shape"][0] if st else r["shape"][-1] for r in fused if r["shape"])
            n_e = dims.most_common(1)[0][0] if dims else 0
            if cfg_e and cfg_e > 0 and cfg_e != n_e and all(r["bytes"] % cfg_e == 0 for r in fused):
                n_e = cfg_e
            if n_e > _MAX_EXPERTS and not cfg_e:
                n_e = 1  # implausible expert dim and no config to check it against: keep one block
            n_e = max(1, int(n_e))
            per_p = sum(r["params"] for r in fused) // n_e
            per_b = sum(r["bytes"] for r in fused) // n_e
            for e in range(n_e):
                ex = L["experts"].setdefault(e, {"id": e, "params": 0, "bytes": 0, "ranges": []})
                ex["params"] += per_p
                ex["bytes"] += per_b
                ex["ranges"] += [[r["file"], r["offset"] + e * (r["bytes"] // n_e), r["bytes"] // n_e, r["name"]]
                                 for r in fused]
        experts = [L["experts"][k] for k in sorted(L["experts"])]
        if (n_main is not None and idx >= n_main) or idx in mtp_idx:
            kind = "mtp"
        elif experts:
            kind = "moe"
        else:
            kind = "dense"
        out_layers.append({
            "index": idx, "kind": kind, "by_cat": L["by_cat"],
            "params": sum(v["params"] for v in L["by_cat"].values()),
            "bytes": sum(v["bytes"] for v in L["by_cat"].values()),
            "n_experts": len(experts), "experts": experts, "tensors": L["tensors"],
        })

    main_layers = [L for L in out_layers if L["kind"] != "mtp"]
    if cfg.get("n_shared") is None and any(L["by_cat"]["shared"]["params"] for L in main_layers):
        cfg["n_shared"] = 1
    n_mtp = sum(1 for L in out_layers if L["kind"] == "mtp")
    if not cfg.get("mtp_layers") and n_mtp:
        cfg["mtp_layers"] = n_mtp

    top_k = _int(cfg.get("top_k")) or 0
    if top_k <= 0 and any(L["n_experts"] for L in main_layers):
        active = None  # routed experts exist, but how many are used per token is unknown
    else:
        active = glob_active
        for L in main_layers:
            k = top_k
            if per_layer_k and L["index"] < len(per_layer_k) and per_layer_k[L["index"]] is not None:
                k = per_layer_k[L["index"]]
            non_exp = L["params"] - L["by_cat"]["experts"]["params"]
            per = (L["by_cat"]["experts"]["params"] / L["n_experts"]) if L["n_experts"] else 0
            active += non_exp + min(max(k, 0), L["n_experts"]) * per

    files = [dict(f) for f in (files or [])]
    first_off = {}
    for t in tensors:
        fn = t.get("file")
        if fn is not None and t["offset"] is not None:
            first_off[fn] = min(first_off.get(fn, t["offset"]), t["offset"])
    for f in files:
        if f.get("header_bytes") is None and f.get("name") in first_off:
            f["header_bytes"] = first_off[f["name"]]

    return {
        "source": source, "format": fmt, "config": cfg, "files": files,
        "header_bytes": sum(f.get("header_bytes") or 0 for f in files),
        "totals": totals,
        "total_params": sum(v["params"] for v in totals.values()),
        "total_bytes": sum(v["bytes"] for v in totals.values()),
        "active_params": int(active) if active is not None else None,
        "n_tensors": len(tensors),
        "layers": out_layers, "global": glob,
    }


def summary(m):
    """Model map without per-tensor / per-expert detail (small enough for the UI)."""
    s = {k: v for k, v in m.items() if k not in ("layers", "global", "_source_fingerprint")}
    s["layers"] = [{k: v for k, v in L.items() if k not in ("experts", "tensors")} |
                   {"expert_bytes": (L["experts"][0]["bytes"] if L["experts"] else 0),
                    "expert_params": (L["experts"][0]["params"] if L["experts"] else 0)}
                   for L in m["layers"]]
    s["global"] = {"by_cat": m["global"]["by_cat"], "tensors": m["global"]["tensors"]}
    return s
