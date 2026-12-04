"""Tests for moeatlas.modelmap with synthetic tensor lists of the main MoE families.

No network: real-model regressions read the existing header caches / local GGUF read-only
and are skipped when those files are missing.
"""
import json
import math
import os
import unittest

from moeatlas import modelmap as mm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
GLM_CONFIG = os.path.join(CACHE, "2bae4be5f2558ac88f05.json")      # zai-org/GLM-5.3 config.json
GLM_ST = os.path.join(CACHE, "456e9c9ced2cc0654751.json")          # zai-org/GLM-5.3 shard headers
GLM_GGUF = os.path.join(CACHE, "9c404205cc3e8acf6fff.json")        # unsloth/GLM-5.3-GGUF UD-IQ1_S headers
QWEN_LOCAL = os.path.join(os.path.expanduser("~"), ".lmstudio", "models", "lmstudio-community",
                          "Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf")

DT = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I8": 1, "I32": 4, "I64": 8}


class Pack:
    """Synthetic tensor list with consecutive offsets per file."""

    def __init__(self, file="model-00001-of-00001.safetensors"):
        self.tensors, self.file, self.off = [], file, {}

    def add(self, name, shape, dtype="BF16", nbytes=None, file=None):
        file = file or self.file
        n = math.prod(shape) if shape else 1
        nb = nbytes if nbytes is not None else int(n * DT.get(dtype, 2))
        off = self.off.get(file, 1000)
        self.tensors.append({"name": name, "dtype": dtype, "shape": list(shape), "file": file,
                             "offset": off, "nbytes": nb, "numel": n})
        self.off[file] = off + nb
        return self.tensors[-1]

    def find(self, name):
        return next(t for t in self.tensors if t["name"] == name)


def kinds(m):
    return [L["kind"] for L in m["layers"]]


class ClassifyTest(unittest.TestCase):
    def test_routers(self):
        for n in ["model.layers.1.block_sparse_moe.gate.weight",            # Mixtral / Phi-MoE / MiniMax
                  "model.layers.1.block_sparse_moe.e_score_correction_bias",  # MiniMax-M2
                  "model.layers.1.mlp.moe_statics.e_score_correction_bias",   # ERNIE-4.5
                  "model.layers.1.mlp.gate.wg.weight",                         # Hunyuan
                  "model.layers.1.mlp.gate.weight", "model.layers.1.mlp.gate.e_score_correction_bias",
                  "model.layers.0.mlp.router.weight", "model.layers.0.mlp.router.bias",  # gpt-oss
                  "model.layers.0.block_sparse_moe.router.layer.weight",      # Granite
                  "language_model.model.layers.1.feed_forward.router.weight"]:  # Llama-4
            self.assertEqual(mm.classify_st(n)[1], "router", n)
        self.assertEqual(mm.classify_st("model.layers.0.mlp.gate_proj.weight")[1], "dense_ffn")

    def test_fused_and_indexed_experts(self):
        for n in ["model.layers.0.mlp.experts.gate_up_proj_blocks", "model.layers.0.mlp.experts.down_proj_scales",
                  "model.layers.0.mlp.experts.gate_up_proj_bias",
                  "model.language_model.layers.3.mlp.experts.gate_up_proj",
                  "language_model.model.layers.0.feed_forward.experts.gate_up_proj",
                  "model.layers.0.block_sparse_moe.input_linear.weight",
                  "model.layers.0.block_sparse_moe.output_linear.weight"]:
            layer, cat, eid = mm.classify_st(n)
            self.assertEqual((cat, eid), ("experts", None), n)
            self.assertIsNotNone(layer, n)
        self.assertEqual(mm.classify_st("model.layers.4.block_sparse_moe.experts.3.w1.weight"), (4, "experts", 3))
        self.assertEqual(mm.classify_st("model.layers.4.mlp.shared_experts.up_proj.weight")[1], "shared")
        self.assertEqual(mm.classify_st("model.layers.4.mlp.shared_mlp.input_linear.weight")[1], "shared")

    def test_prefixed_stacks_are_not_main_layers(self):
        self.assertEqual(mm.classify_st("mtp.layers.0.mlp.experts.0.gate_proj.weight")[0], None)
        self.assertEqual(mm.classify_st("talker.model.layers.2.self_attn.q_proj.weight")[0], None)
        self.assertEqual(mm.classify_st("model.language_model.layers.7.self_attn.q_proj.weight")[0], 7)
        self.assertEqual(mm.classify_st("thinker.model.layers.5.mlp.experts.1.up_proj.weight")[:2], (5, "experts"))

    def test_gguf_legacy_and_fused(self):
        self.assertEqual(mm.classify_gguf("blk.4.ffn_gate.0.weight"), (4, "experts", 0))
        self.assertEqual(mm.classify_gguf("blk.4.ffn_down.7.weight"), (4, "experts", 7))
        self.assertEqual(mm.classify_gguf("blk.4.ffn_gate_exps.weight"), (4, "experts", None))
        self.assertEqual(mm.classify_gguf("blk.4.ffn_gate_inp.weight"), (4, "router", None))
        self.assertEqual(mm.classify_gguf("blk.4.ffn_gate.weight"), (4, "dense_ffn", None))

    def test_aux_tensors(self):
        for n in ["x.gate_up_proj_scales", "x.weight_shape", "x.weight_scale", "x.weight_scale_2",
                  "x.weight_global_scale", "x.weight_scale_inv", "x.weight_zero_point", "x.qzeros", "x.scales",
                  "x.g_idx", "x.weight.absmax", "x.weight.quant_state.bitsandbytes__nf4"]:
            self.assertTrue(mm._is_scale(n), n)
        for n in ["x.weight", "x.weight_packed", "x.gate_up_proj_blocks", "x.bias"]:
            self.assertFalse(mm._is_scale(n), n)


class DeepSeekStyleTest(unittest.TestCase):
    """DeepSeek-V3 / GLM-5.3 layout: FP8 per-expert weights, scale_inv, dense first layers, MTP as layer n."""

    def build(self):
        p = Pack()
        p.add("model.embed_tokens.weight", [32, 8])
        p.add("lm_head.weight", [32, 8])
        p.add("model.norm.weight", [8])

        def attn(L):
            p.add(f"model.layers.{L}.self_attn.q_proj.weight", [8, 8], "F8_E4M3")
            p.add(f"model.layers.{L}.self_attn.q_proj.weight_scale_inv", [1, 1], "F32")

        def moe(L):
            p.add(f"model.layers.{L}.mlp.gate.weight", [4, 8])
            p.add(f"model.layers.{L}.mlp.gate.e_score_correction_bias", [4], "F32")
            for e in range(4):
                for w in ("gate_proj", "up_proj", "down_proj"):
                    p.add(f"model.layers.{L}.mlp.experts.{e}.{w}.weight", [4, 8], "F8_E4M3")
                    p.add(f"model.layers.{L}.mlp.experts.{e}.{w}.weight_scale_inv", [1, 1], "F32")
            for w in ("gate_proj", "up_proj", "down_proj"):
                p.add(f"model.layers.{L}.mlp.shared_experts.{w}.weight", [4, 8], "F8_E4M3")

        attn(0)
        for w in ("gate_proj", "up_proj", "down_proj"):
            p.add(f"model.layers.0.mlp.{w}.weight", [16, 8], "F8_E4M3")
        p.add("model.layers.0.input_layernorm.weight", [8])
        for L in (1, 2):
            attn(L)
            moe(L)
            p.add(f"model.layers.{L}.input_layernorm.weight", [8])
        p.add("model.layers.3.eh_proj.weight", [8, 16])
        p.add("model.layers.3.enorm.weight", [8])
        attn(3)
        moe(3)
        cfg = {"architectures": ["DeepseekV3ForCausalLM"], "num_hidden_layers": 3, "n_routed_experts": 4,
               "num_experts_per_tok": 2, "n_shared_experts": 1, "first_k_dense_replace": 1,
               "num_nextn_predict_layers": 1,
               "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}
        return mm.build("safetensors", p.tensors, config=cfg), p

    def test_numbers(self):
        m, _ = self.build()
        self.assertEqual(kinds(m), ["dense", "moe", "moe", "mtp"])
        self.assertEqual([L["n_experts"] for L in m["layers"]], [0, 4, 4, 4])
        self.assertEqual(m["layers"][1]["experts"][2]["params"], 96)
        self.assertEqual(len(m["layers"][1]["experts"][2]["ranges"]), 6)  # 3 weights + 3 scales
        # dense 456 + 2 x (204 non-expert + 2 x 96) + global 520; MTP layer not active
        self.assertEqual(m["active_params"], 1768)
        self.assertEqual(m["total_params"], 2868)
        self.assertEqual(m["config"]["mtp_layers"], 1)


class QwenMoeTest(unittest.TestCase):
    def test_qwen3_moe(self):
        p = Pack()
        p.add("model.embed_tokens.weight", [10, 4])
        p.add("lm_head.weight", [10, 4])
        p.add("model.norm.weight", [4])
        for L in range(2):
            for w in ("q_proj", "k_proj", "v_proj", "o_proj"):
                p.add(f"model.layers.{L}.self_attn.{w}.weight", [4, 4])
            p.add(f"model.layers.{L}.self_attn.q_norm.weight", [2])
            p.add(f"model.layers.{L}.self_attn.k_norm.weight", [2])
            p.add(f"model.layers.{L}.mlp.gate.weight", [8, 4])
            p.add(f"model.layers.{L}.input_layernorm.weight", [4])
            p.add(f"model.layers.{L}.post_attention_layernorm.weight", [4])
            for e in range(8):
                p.add(f"model.layers.{L}.mlp.experts.{e}.gate_proj.weight", [6, 4])
                p.add(f"model.layers.{L}.mlp.experts.{e}.up_proj.weight", [6, 4])
                p.add(f"model.layers.{L}.mlp.experts.{e}.down_proj.weight", [4, 6])
        cfg = {"architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 2, "num_experts": 8,
               "num_experts_per_tok": 2, "moe_intermediate_size": 6}
        m = mm.build("safetensors", p.tensors, config=cfg)
        self.assertEqual(kinds(m), ["moe", "moe"])
        self.assertEqual(m["layers"][0]["by_cat"]["router"]["params"], 32)
        self.assertEqual(m["active_params"], 2 * (108 + 2 * 72) + 84)
        self.assertEqual(m["total_params"], 2 * (108 + 8 * 72) + 84)
        self.assertIsNone(m["config"]["n_shared"])

    def qwen35(self):
        p = Pack()
        p.add("model.language_model.embed_tokens.weight", [10, 4])
        p.add("lm_head.weight", [10, 4])
        p.add("model.language_model.norm.weight", [4])
        p.add("model.visual.blocks.0.attn.qkv.weight", [12, 4])
        for L in range(2):
            pre = f"model.language_model.layers.{L}"
            p.add(f"{pre}.linear_attn.in_proj_qkv.weight", [12, 4])
            p.add(f"{pre}.mlp.gate.weight", [4, 4])
            p.add(f"{pre}.mlp.experts.gate_up_proj", [4, 6, 4])
            p.add(f"{pre}.mlp.experts.down_proj", [4, 4, 3])
            for w, s in (("gate_proj", [3, 4]), ("up_proj", [3, 4]), ("down_proj", [4, 3])):
                p.add(f"{pre}.mlp.shared_expert.{w}.weight", s)
            p.add(f"{pre}.mlp.shared_expert_gate.weight", [1, 4])
            p.add(f"{pre}.input_layernorm.weight", [4])
        p.add("mtp.fc.weight", [4, 8])
        p.add("mtp.norm.weight", [4])
        p.add("mtp.pre_fc_norm_hidden.weight", [4])
        p.add("mtp.layers.0.self_attn.q_proj.weight", [4, 4])
        p.add("mtp.layers.0.mlp.gate.weight", [4, 4])
        for e in range(4):
            for w, s in (("gate_proj", [3, 4]), ("up_proj", [3, 4]), ("down_proj", [4, 3])):
                p.add(f"mtp.layers.0.mlp.experts.{e}.{w}.weight", s)
        cfg = {"architectures": ["Qwen3_5MoeForConditionalGeneration"], "model_type": "qwen3_5_moe",
               "text_config": {"num_hidden_layers": 2, "num_experts": 4, "num_experts_per_tok": 2,
                               "moe_intermediate_size": 3, "shared_expert_intermediate_size": 3,
                               "mtp_num_hidden_layers": 1, "hidden_size": 4}}
        return mm.build("safetensors", p.tensors, config=cfg), p

    def test_qwen35_fused_experts_and_mtp(self):
        m, p = self.qwen35()
        self.assertEqual([L["index"] for L in m["layers"]], [0, 1, 2])
        self.assertEqual(kinds(m), ["moe", "moe", "mtp"])
        self.assertEqual([L["n_experts"] for L in m["layers"]], [4, 4, 4])
        L0 = m["layers"][0]
        self.assertEqual([e["params"] for e in L0["experts"]], [36] * 4)
        gu = p.find("model.language_model.layers.0.mlp.experts.gate_up_proj")
        rng = [r for r in L0["experts"][3]["ranges"] if r[3] == gu["name"]][0]
        self.assertEqual(rng, [gu["file"], gu["offset"] + 3 * 48, 48, gu["name"]])
        mtp = m["layers"][2]
        self.assertEqual([e["params"] for e in mtp["experts"]], [36] * 4)
        self.assertIn("mtp.fc.weight", [t["name"] for t in mtp["tensors"]])
        self.assertFalse([t for t in m["global"]["tensors"] if t["name"].startswith("mtp.")])
        self.assertEqual(m["config"]["mtp_layers"], 1)
        self.assertEqual(m["config"]["n_shared"], 1)
        self.assertEqual(m["config"]["n_experts"], 4)
        # 2 x (108 non-expert + 2 x 36) + embed/norm 84; vision and MTP excluded
        self.assertEqual(m["active_params"], 444)
        self.assertEqual(m["total_params"], 2 * 252 + 216 + 84 + 48)

    def test_qwen3_next_mtp_does_not_collide_with_layer0(self):
        p = Pack()
        for L in range(2):
            p.add(f"model.layers.{L}.self_attn.q_proj.weight", [10, 10])
            for e in range(2):
                p.add(f"model.layers.{L}.mlp.experts.{e}.up_proj.weight", [10, 10])
        p.add("mtp.layers.0.self_attn.q_proj.weight", [10, 10])
        for e in range(2):
            p.add(f"mtp.layers.0.mlp.experts.{e}.up_proj.weight", [10, 10])
        cfg = {"num_hidden_layers": 2, "num_experts": 2, "num_experts_per_tok": 1, "mtp_num_hidden_layers": 1}
        m = mm.build("safetensors", p.tensors, config=cfg)
        self.assertEqual([(L["index"], L["kind"]) for L in m["layers"]], [(0, "moe"), (1, "moe"), (2, "mtp")])
        self.assertEqual([e["params"] for e in m["layers"][0]["experts"]], [100, 100])
        self.assertEqual(m["layers"][0]["params"], 300)
        self.assertEqual(m["active_params"], 400)

    def test_mtp_without_layer_count_in_config(self):
        p = Pack()
        p.add("model.layers.0.mlp.experts.0.up_proj.weight", [2, 2])
        p.add("model.layers.1.mlp.experts.0.up_proj.weight", [2, 2])
        p.add("mtp.layers.0.mlp.experts.0.up_proj.weight", [2, 2])
        m = mm.build("safetensors", p.tensors, config={"num_experts_per_tok": 1})
        self.assertEqual([(L["index"], L["kind"]) for L in m["layers"]], [(0, "moe"), (1, "moe"), (2, "mtp")])


class FamilyTest(unittest.TestCase):
    def test_mixtral(self):
        p = Pack()
        p.add("model.embed_tokens.weight", [10, 4])
        for L in range(2):
            p.add(f"model.layers.{L}.self_attn.q_proj.weight", [4, 4])
            p.add(f"model.layers.{L}.block_sparse_moe.gate.weight", [8, 4])
            for e in range(8):
                for w in ("w1", "w2", "w3"):
                    p.add(f"model.layers.{L}.block_sparse_moe.experts.{e}.{w}.weight", [5, 4])
        cfg = {"architectures": ["MixtralForCausalLM"], "num_hidden_layers": 2, "num_local_experts": 8,
               "num_experts_per_tok": 2}
        m = mm.build("safetensors", p.tensors, config=cfg)
        self.assertEqual(kinds(m), ["moe", "moe"])
        bc = m["layers"][0]["by_cat"]
        self.assertEqual((bc["router"]["params"], bc["other"]["params"]), (32, 0))
        self.assertEqual(m["active_params"], 2 * (16 + 32 + 2 * 60) + 40)

    def gpt_oss(self, with_quant_config=True):
        p = Pack()
        p.add("model.embed_tokens.weight", [10, 64])
        p.add("lm_head.weight", [10, 64])
        p.add("model.norm.weight", [64])
        pre = "model.layers.0"
        p.add(f"{pre}.input_layernorm.weight", [64])
        p.add(f"{pre}.post_attention_layernorm.weight", [64])
        p.add(f"{pre}.self_attn.q_proj.weight", [64, 64])
        p.add(f"{pre}.self_attn.sinks", [4])
        p.add(f"{pre}.mlp.router.weight", [4, 64])
        p.add(f"{pre}.mlp.router.bias", [4])
        p.add(f"{pre}.mlp.experts.gate_up_proj_blocks", [4, 64, 2, 16], "U8")
        p.add(f"{pre}.mlp.experts.gate_up_proj_scales", [4, 64, 2], "U8")
        p.add(f"{pre}.mlp.experts.gate_up_proj_bias", [4, 64])
        p.add(f"{pre}.mlp.experts.down_proj_blocks", [4, 64, 1, 16], "U8")
        p.add(f"{pre}.mlp.experts.down_proj_scales", [4, 64, 1], "U8")
        p.add(f"{pre}.mlp.experts.down_proj_bias", [4, 64])
        cfg = {"architectures": ["GptOssForCausalLM"], "num_hidden_layers": 1, "num_local_experts": 4,
               "num_experts_per_tok": 2, "experts_per_token": 2}
        if with_quant_config:
            cfg["quantization_config"] = {"quant_method": "mxfp4"}
        return mm.build("safetensors", p.tensors, config=cfg), p

    def test_gpt_oss_mxfp4(self):
        for qc in (True, False):
            m, p = self.gpt_oss(qc)
            L = m["layers"][0]
            self.assertEqual((L["kind"], L["n_experts"]), ("moe", 4))
            # blocks count 2 params per byte, scales count 0
            self.assertEqual(L["by_cat"]["experts"]["params"], 16384 + 256 + 8192 + 256)
            self.assertEqual(L["experts"][0]["params"], 6272)
            self.assertEqual(L["by_cat"]["router"]["params"], 260)
            blocks = p.find("model.layers.0.mlp.experts.gate_up_proj_blocks")
            rng = [r for r in L["experts"][1]["ranges"] if r[3] == blocks["name"]][0]
            self.assertEqual(rng[1:3], [blocks["offset"] + 2048, 2048])
            self.assertEqual(m["total_params"], 4488 + 25088 + 1344)
            self.assertEqual(m["active_params"], 4488 + 2 * 6272 + 1344)
            self.assertEqual(m["total_bytes"], sum(t["nbytes"] for t in p.tensors))

    def test_llama4_fused_interleaved(self):
        p = Pack()
        p.add("language_model.model.embed_tokens.weight", [10, 8])
        p.add("language_model.lm_head.weight", [10, 8])
        p.add("language_model.model.norm.weight", [8])
        p.add("vision_model.patch_embedding.linear.weight", [8, 8])
        p.add("multi_modal_projector.linear_1.weight", [8, 8])
        pre0, pre1 = "language_model.model.layers.0", "language_model.model.layers.1"
        for pre in (pre0, pre1):
            p.add(f"{pre}.self_attn.q_proj.weight", [8, 8])
        for w in ("gate_proj", "up_proj", "down_proj"):
            p.add(f"{pre0}.feed_forward.{w}.weight", [12, 8])
        p.add(f"{pre1}.feed_forward.router.weight", [4, 8])
        p.add(f"{pre1}.feed_forward.experts.gate_up_proj", [4, 8, 12])
        p.add(f"{pre1}.feed_forward.experts.down_proj", [4, 6, 8])
        for w in ("gate_proj", "up_proj", "down_proj"):
            p.add(f"{pre1}.feed_forward.shared_expert.{w}.weight", [6, 8])
        cfg = {"architectures": ["Llama4ForConditionalGeneration"],
               "text_config": {"num_hidden_layers": 2, "num_local_experts": 4, "num_experts_per_tok": 1,
                               "interleave_moe_layer_step": 2}}
        m = mm.build("safetensors", p.tensors, config=cfg)
        self.assertEqual(kinds(m), ["dense", "moe"])
        self.assertEqual(m["layers"][0]["by_cat"]["dense_ffn"]["params"], 288)
        self.assertEqual([e["params"] for e in m["layers"][1]["experts"]], [144] * 4)
        self.assertEqual(m["totals"]["embed"]["params"], 160)
        self.assertEqual(m["totals"]["vision"]["params"], 64)
        self.assertEqual(m["config"]["n_shared"], 1)
        self.assertEqual(m["active_params"], (64 + 288) + (64 + 32 + 144 + 144) + 160 + 8 + 64)

    def test_hunyuan_list_topk(self):
        p = Pack()
        for L in range(2):
            p.add(f"model.layers.{L}.self_attn.q_proj.weight", [4, 4])
            p.add(f"model.layers.{L}.mlp.gate.wg.weight", [4, 4])
            p.add(f"model.layers.{L}.mlp.shared_mlp.gate_proj.weight", [3, 4])
            for e in range(4):
                p.add(f"model.layers.{L}.mlp.experts.{e}.gate_proj.weight", [3, 4])
        cfg = {"architectures": ["HunYuanMoEV1ForCausalLM"], "num_hidden_layers": 2, "num_experts": 4,
               "moe_topk": [2, 1], "num_shared_expert": [1, 1], "moe_intermediate_size": [3, 3]}
        m = mm.build("safetensors", p.tensors, config=cfg)
        self.assertEqual(m["config"]["top_k"], 2)
        self.assertEqual(m["config"]["n_shared"], 1)
        self.assertEqual(m["config"]["expert_ffn"], 3)
        self.assertEqual(m["layers"][0]["by_cat"]["router"]["params"], 16)
        self.assertEqual(m["layers"][0]["by_cat"]["shared"]["params"], 12)
        self.assertEqual(m["active_params"], (44 + 2 * 12) + (44 + 1 * 12))
        cfg["moe_topk"] = [8] * 32
        self.assertEqual(mm.build("safetensors", p.tensors, config=cfg)["config"]["top_k"], 8)

    def test_ernie_keys(self):
        p = Pack()
        p.add("model.layers.0.self_attn.q_proj.weight", [10, 10])
        p.add("model.layers.0.mlp.moe_statics.e_score_correction_bias", [1, 4], "F32")
        for e in range(4):
            p.add(f"model.layers.0.mlp.experts.{e}.up_gate_proj.weight", [10, 10])
        cfg = {"num_hidden_layers": 1, "moe_num_experts": 4, "moe_k": 2, "moe_num_shared_experts": 2}
        m = mm.build("safetensors", p.tensors, config=cfg)
        self.assertEqual({k: m["config"][k] for k in ("n_experts", "top_k", "n_shared")},
                         {"n_experts": 4, "top_k": 2, "n_shared": 2})
        self.assertEqual(m["layers"][0]["by_cat"]["router"]["params"], 4)
        self.assertEqual(m["active_params"], 304)

    def test_nested_configs(self):
        cfg = mm._cfg_from_hf({"ffn_config": {"moe_num_experts": 16, "moe_top_k": 4}, "num_hidden_layers": 40})
        self.assertEqual((cfg["n_experts"], cfg["top_k"], cfg["n_layers"]), (16, 4, 40))
        cfg = mm._cfg_from_hf({"thinker_config": {"text_config": {"num_experts": 128, "num_experts_per_tok": 8,
                                                                   "num_hidden_layers": 48}}})
        self.assertEqual((cfg["n_experts"], cfg["top_k"], cfg["n_layers"]), (128, 8, 48))

    def test_unknown_top_k_gives_no_active(self):
        p = Pack()
        p.add("model.layers.0.self_attn.q_proj.weight", [4, 4])
        p.add("model.layers.0.mlp.experts.0.up_proj.weight", [4, 4])
        m = mm.build("safetensors", p.tensors, config={"num_hidden_layers": 1})
        self.assertIsNone(m["active_params"])
        self.assertIsNone(mm.summary(m)["active_params"])
        dense = Pack()
        dense.add("model.layers.0.self_attn.q_proj.weight", [4, 4])
        dense.add("model.layers.0.mlp.up_proj.weight", [4, 4])
        m = mm.build("safetensors", dense.tensors, config={"num_hidden_layers": 1})
        self.assertEqual(m["active_params"], m["total_params"])

    def test_granite_fused(self):
        p = Pack()
        p.add("model.layers.0.block_sparse_moe.router.layer.weight", [4, 8])
        p.add("model.layers.0.block_sparse_moe.input_linear.weight", [4, 12, 8])
        p.add("model.layers.0.block_sparse_moe.output_linear.weight", [4, 8, 6])
        p.add("model.layers.0.shared_mlp.input_linear.weight", [12, 8])
        cfg = {"num_hidden_layers": 1, "num_local_experts": 4, "num_experts_per_tok": 2}
        m = mm.build("safetensors", p.tensors, config=cfg)
        L = m["layers"][0]
        self.assertEqual((L["kind"], L["n_experts"]), ("moe", 4))
        self.assertEqual(L["experts"][0]["params"], (384 + 192) // 4)
        self.assertEqual(L["by_cat"]["router"]["params"], 32)

    def test_dbrx_checkpoint_layout(self):
        # Original DBRX BF16 names and shapes, reconstructed without loading weights.
        cfg = {"architectures": ["DbrxForCausalLM"], "model_type": "dbrx", "d_model": 6144, "n_layers": 40,
               "max_seq_len": 32_768, "vocab_size": 100_352,
               "ffn_config": {"ffn_hidden_size": 10_752, "moe_num_experts": 16, "moe_top_k": 4}}
        projections = [f"ffn.experts.mlp.{name}" for name in ("w1", "v1", "w2")]
        block = [(name, [172_032, 6144], "experts") for name in projections] + [
            ("ffn.router.layer.weight", [16, 6144], "router"),
            ("norm_attn_norm.attn.Wqkv.weight", [8192, 6144], "attention"),
            ("norm_attn_norm.attn.out_proj.weight", [6144, 6144], "attention"),
            ("norm_attn_norm.norm_1.weight", [6144], "norm"),
            ("norm_attn_norm.norm_2.weight", [6144], "norm"),
        ]
        global_tensors = [
            ("transformer.wte.weight", [100_352, 6144], "embed"),
            ("lm_head.weight", [100_352, 6144], "embed"),
            ("transformer.norm_f.weight", [6144], "norm"),
        ]
        p = Pack()
        for name, shape, _ in global_tensors:
            p.add(name, shape)
        for i in range(40):
            for name, shape, _ in block:
                p.add(f"transformer.blocks.{i}.{name}", shape)

        m = mm.build("safetensors", p.tensors, config=cfg)
        expected_config = {"n_layers": 40, "hidden_size": 6144, "context": 32_768, "expert_ffn": 10_752,
                           "dense_ffn": None, "n_experts": 16, "top_k": 4}
        self.assertEqual({k: m["config"][k] for k in expected_config}, expected_config)
        self.assertEqual([layer["index"] for layer in m["layers"]], list(range(40)))
        self.assertEqual(kinds(m), ["moe"] * 40)
        self.assertEqual([layer["n_experts"] for layer in m["layers"]], [16] * 40)

        last = m["layers"][-1]
        prefix = "transformer.blocks.39."
        self.assertEqual({t["name"]: t["cat"] for t in last["tensors"]},
                         {prefix + name: cat for name, _, cat in block})
        self.assertEqual({t["name"]: t["cat"] for t in m["global"]["tensors"]},
                         {name: cat for name, _, cat in global_tensors})

        expert = last["experts"][7]
        stride = 132_120_576  # 10,752 x 6,144 BF16 weights per projection and expert
        expected_ranges = []
        for projection in projections:
            tensor = p.find(prefix + projection)
            expected_ranges.append([tensor["file"], tensor["offset"] + 7 * stride, stride, tensor["name"]])
        self.assertEqual(expert["ranges"], expected_ranges)
        self.assertEqual(expert["bytes"], 3 * stride)
        self.assertEqual(m["total_params"], 131_596_523_520)
        self.assertEqual(m["total_bytes"], 263_193_047_040)
        self.assertEqual(m["active_params"], 36_469_708_800)

    def test_side_stack_is_not_merged(self):
        p = Pack()
        p.add("thinker.model.embed_tokens.weight", [10, 4])
        p.add("thinker.model.layers.0.self_attn.q_proj.weight", [4, 4])
        p.add("thinker.model.layers.0.mlp.up_proj.weight", [4, 4])
        p.add("talker.model.layers.0.self_attn.q_proj.weight", [4, 4])
        p.add("talker.model.norm.weight", [4])
        p.add("talker.model.embed_tokens.weight", [10, 4])
        p.add("thinker.audio_tower.layers.0.self_attn.q_proj.weight", [4, 4])
        m = mm.build("safetensors", p.tensors, config={"thinker_config": {"text_config": {"num_hidden_layers": 1}}})
        self.assertEqual([L["index"] for L in m["layers"]], [0])
        self.assertEqual(m["layers"][0]["params"], 32)
        self.assertEqual(m["active_params"], 32 + 40)

    def test_unknown_prefix_fallback(self):
        p = Pack()
        for L in range(3):
            p.add(f"foo.bar.layers.{L}.self_attn.q_proj.weight", [4, 4])
        m = mm.build("safetensors", p.tensors, config={})
        self.assertEqual([L["index"] for L in m["layers"]], [0, 1, 2])
        self.assertEqual(m["active_params"], 48)


class PackedQuantTest(unittest.TestCase):
    def test_compressed_tensors_int4(self):
        # Kimi-K2-Thinking: int32 weight_packed (8 x 4-bit), weight_scale, weight_shape
        p = Pack()
        for e in range(2):
            p.add(f"model.layers.0.mlp.experts.{e}.gate_proj.weight_packed", [8, 4], "I32")
            p.add(f"model.layers.0.mlp.experts.{e}.gate_proj.weight_scale", [8, 1])
            p.add(f"model.layers.0.mlp.experts.{e}.gate_proj.weight_shape", [2], "I32")
        cfg = {"num_hidden_layers": 1, "n_routed_experts": 2, "num_experts_per_tok": 1,
               "quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
                                       "config_groups": {"group_0": {"weights": {"num_bits": 4, "group_size": 32}}}}}
        m = mm.build("safetensors", p.tensors, config=cfg)
        self.assertEqual([e["params"] for e in m["layers"][0]["experts"]], [256, 256])
        self.assertEqual(m["total_params"], 512)

    def test_nvfp4(self):
        p = Pack()
        p.add("model.layers.0.mlp.experts.0.down_proj.weight", [8, 16], "U8")
        p.add("model.layers.0.mlp.experts.0.down_proj.weight_scale", [8, 2], "F8_E4M3")
        p.add("model.layers.0.mlp.experts.0.down_proj.weight_scale_2", [], "F32")
        p.add("model.layers.0.mlp.experts.0.down_proj.input_scale", [], "F32")
        for cfg in ({"num_hidden_layers": 1, "num_experts_per_tok": 1},
                    {"num_hidden_layers": 1, "num_experts_per_tok": 1,
                     "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}):
            m = mm.build("safetensors", p.tensors, config=cfg)
            self.assertEqual(m["total_params"], 256)

    def test_gptq(self):
        p = Pack()
        p.add("model.layers.0.mlp.experts.0.up_proj.qweight", [2, 8], "I32")
        p.add("model.layers.0.mlp.experts.0.up_proj.qzeros", [1, 1], "I32")
        p.add("model.layers.0.mlp.experts.0.up_proj.scales", [1, 8], "F16")
        p.add("model.layers.0.mlp.experts.0.up_proj.g_idx", [16], "I32")
        cfg = {"num_hidden_layers": 1, "num_experts_per_tok": 1,
               "quantization_config": {"quant_method": "gptq", "bits": 4}}
        self.assertEqual(mm.build("safetensors", p.tensors, config=cfg)["total_params"], 128)


class GGUFTest(unittest.TestCase):
    META = {"general.architecture": "llama", "llama.block_count": 1, "llama.expert_count": 8,
            "llama.expert_used_count": 2}

    def test_legacy_per_expert(self):
        p = Pack("mixtral.gguf")
        p.add("token_embd.weight", [4, 10], "F16")
        p.add("blk.0.attn_q.weight", [4, 4], "F16")
        p.add("blk.0.attn_norm.weight", [4], "F32")
        p.add("blk.0.ffn_gate_inp.weight", [4, 8], "F32")
        for e in range(8):
            for w in ("gate", "up", "down"):
                p.add(f"blk.0.ffn_{w}.{e}.weight", [4, 6], "Q4_K", nbytes=20)
        m = mm.build("gguf", p.tensors, meta=self.META)
        L = m["layers"][0]
        self.assertEqual((L["kind"], L["n_experts"]), ("moe", 8))
        self.assertEqual(L["experts"][5]["params"], 72)
        self.assertEqual(L["experts"][5]["bytes"], 60)
        self.assertEqual(m["active_params"], 16 + 4 + 32 + 2 * 72 + 40)
        self.assertEqual(m["total_params"], 52 + 576 + 40)

    def test_fused(self):
        p = Pack("m.gguf")
        t = p.add("blk.0.ffn_gate_exps.weight", [4, 6, 8], "Q4_K", nbytes=800)
        p.add("blk.0.ffn_gate_inp.weight", [4, 8], "F32")
        m = mm.build("gguf", p.tensors, meta=self.META)
        L = m["layers"][0]
        self.assertEqual(L["n_experts"], 8)
        self.assertEqual(L["experts"][3]["ranges"], [[t["file"], t["offset"] + 300, 100, t["name"]]])
        self.assertEqual(m["active_params"], 32 + 2 * 24)


@unittest.skipUnless(os.path.exists(GLM_CONFIG) and os.path.exists(GLM_ST), "GLM-5.3 header cache missing")
class GLM53SafetensorsRegression(unittest.TestCase):
    def test_glm53(self):
        with open(GLM_CONFIG, encoding="utf-8") as f:
            cfg = json.load(f)
        with open(GLM_ST, encoding="utf-8") as f:
            st = json.load(f)
        m = mm.build("safetensors", st["tensors"], config=cfg, files=st["files"], source="hf:zai-org/GLM-5.3")
        self.assertEqual(m["total_params"], 753_329_940_480)
        self.assertEqual(m["active_params"], 41_250_530_304)
        ks = kinds(m)
        self.assertEqual((ks.count("dense"), ks.count("moe"), ks.count("mtp")), (3, 75, 1))
        self.assertEqual(m["layers"][-1]["index"], 78)
        self.assertEqual(m["layers"][10]["n_experts"], 256)
        self.assertEqual({k: m["config"][k] for k in ("n_experts", "top_k", "n_shared", "mtp_layers")},
                         {"n_experts": 256, "top_k": 8, "n_shared": 1, "mtp_layers": 1})


@unittest.skipUnless(os.path.exists(GLM_GGUF), "Unsloth GLM-5.3 GGUF header cache missing")
class GLM53GGUFRegression(unittest.TestCase):
    def test_glm53_gguf(self):
        with open(GLM_GGUF, encoding="utf-8") as f:
            d = json.load(f)
        m = mm.build("gguf", d["tensors"], meta=d["meta"], files=d["files"], source="x")
        self.assertEqual(m["total_params"], 753_864_139_008)
        self.assertEqual(m["active_params"], 41_784_728_832)
        ks = kinds(m)
        self.assertEqual((ks.count("dense"), ks.count("moe"), ks.count("mtp")), (3, 75, 1))
        self.assertEqual(m["layers"][3]["n_experts"], 256)


@unittest.skipUnless(os.path.exists(QWEN_LOCAL), "local Qwen3.5-4B GGUF missing")
class LocalQwenRegression(unittest.TestCase):
    def test_qwen35_4b_dense(self):
        from moeatlas import gguf_reader
        if not hasattr(gguf_reader, "parse_local"):
            self.skipTest("gguf_reader.parse_local missing")
        r = gguf_reader.parse_local(QWEN_LOCAL)
        m = mm.build("gguf", r["tensors"], meta=r["metadata"], source="file:" + QWEN_LOCAL)
        self.assertEqual(kinds(m), ["dense"] * 32)
        self.assertEqual(m["active_params"], m["total_params"])
        self.assertEqual(m["total_params"], 4_205_751_296)


if __name__ == "__main__":
    unittest.main()
