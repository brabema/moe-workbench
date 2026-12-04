"use strict";
// MoE Atlas explorer UI. All model-derived text goes through textContent (never innerHTML).

const TEXT = {
  doc_title: "MoE Atlas · explorer",
  subtitle: "MoE model explorer · step 5: imatrix import, virtual pruning and pruning curve", source: "Source", load: "Load",
  src_label: "Source: Hugging Face repo or local .gguf path", progress: "Load progress",
  reload: "Re-read", reload_title: "Re-read the headers, bypassing the cache",
  reload_confirm: "Re-read without the cache? For remote sources the headers are downloaded again.",
  breakdown: "Where the model goes", params: "params", bytes: "bytes", layers: "Layers",
  pick_layer: "Pick a layer from the list.", no_layers: "No layers found in this model.", experts_title: "Experts",
  experts_hint: "Hover an expert for details, click (or press Enter) to pin; with the keyboard, move with the arrow keys. After a measurement the colours show the measured usage (see the legend).",
  tensors_title: "Tensors", t_name: "Name", t_cat: "Category", t_dtype: "Type", t_shape: "Shape",
  t_params: "Params", t_bytes: "Size", t_file: "File", global_title: "Tensors outside layers", files_title: "Files",
  g_remote: "Remote (Hugging Face, headers only)", g_local: "Local (LM Studio)", g_custom: "Custom source…",
  parts_n: "{n} files", parts_n_one: "{n} file",
  c_arch: "Architecture", c_total: "Total params", c_active: "Active / token", c_layers: "Layers",
  c_experts: "Experts / layer", c_size: "Size", c_tensors: "Tensors", c_fetched: "Header data",
  vocab: "vocab",
  s_active: "{p} of the full model", s_active_unknown: "top-k unknown", s_layers: "{d} dense · {m} MoE · {t} MTP",
  s_experts: "{k} active · {s} shared",
  s_size: "{n} files · {f}", s_size_one: "{n} file · {f}", s_fetched: "headers only: {p} of the files",
  s_downloaded: "downloaded now: {b}", s_from_cache: "from cache", s_local: "from local file",
  cat_experts: "experts", cat_shared: "shared expert", cat_router: "router", cat_attention: "attention",
  cat_dense_ffn: "dense FFN", cat_embed: "embedding / output", cat_norm: "norm", cat_vision: "vision", cat_other: "other",
  k_dense: "dense", k_moe: "MoE", k_mtp: "MTP", layer: "Layer", layer_n: "{n} layers", layer_n_one: "{n} layer",
  d_params: "Params", d_size: "Size", d_experts: "Experts", d_per_expert: "One expert", d_attn: "Attention", d_router: "Router",
  e_title: "Expert #{id}", e_params: "params", e_size: "size", e_ranges: "Location in files",
  e_file: "file", e_offset: "offset", e_len: "length", e_tensor: "tensor",
  hidden_exp: "{n} expert tensors hidden (shown in the grid).", show_all: "Show all", hide_exp: "Hide expert tensors",
  no_experts: "This layer has no experts (dense layer).", job_start: "starting", loading_layer: "loading layer…",
  files_note: "{n} files, {s} total", files_note_one: "{n} file, {s} total", err_load: "Load error",
  err_layer: "Could not load the layer", reload_model: "Reload model", st: "safetensors", gg: "GGUF",
  // pruning (milestone 2)
  mode_group: "Grid mode", mode_inspect: "Inspect", mode_prune: "Prune",
  prune_hint: "Prune mode: click (or press Enter / Space) an expert to mark it for removal, again to unmark; move with the arrow keys. Every layer with experts must lose the same number of experts.",
  grid_prune: "Experts, prune mode: a pressed cell is marked for removal",
  marked: "marked for removal",
  layer_marks: "{n} experts marked for removal in this layer, {k} remain.",
  layer_marks_none: "No expert is marked for removal in this layer yet.",
  rm_title: "experts marked for removal: {n}",
  plan_title: "Pruning plan", plan_empty: "nothing marked", plan_count: "marked: {n} · layers: {l}",
  p_removed: "Marked for removal", p_removed_s: "in {l} of {t} expert layers",
  p_keep: "Kept per layer (K)", p_keep_s: "of {e} · top-{k}", p_keep_mixed: "not uniform",
  p_size: "Estimated new size", p_params: "Params after", p_was: "now {b}", p_saved: "−{d} ({p})",
  p_layers: "Per layer",
  p_layers_none: "Nothing marked. In prune mode click experts, or use the tools below.",
  chip_title: "experts kept: {k} · go to layer",
  ok_uniform: "Uniform: every expert layer keeps {k} experts (of {e}).",
  bad_uniform: "Not uniform: every expert layer must keep the same number of experts. Most layers keep {k}; different: {list}.",
  warn_topk: "K = {k} is below top-k ({t}): at least {t} experts must remain per layer.",
  warn_zero: "Not every expert can be removed.",
  warn_groups: "This model uses group-limited routing (expert_group_count > 1): pruning it is not supported yet.",
  warn_chunks: "This model uses expert groups (experts_per_group > 1, GroveMoE-style): pruning it is not supported yet.",
  warn_legacy: "Old GGUF with one tensor per expert: pruning is not supported.",
  warn_copy_ok: "A full copy can be exported.",
  tools_title: "Tools", no_layer_sel: "no layer selected",
  pt_copy: "Copy marks: {l} → all layers", pt_clear_layer: "Clear marks: {l}", pt_clear_all: "Clear all marks",
  pt_range: "Range", pt_range_layer: "Mark in {l}", pt_range_all: "Mark in all layers",
  pt_rand_n: "Random, per layer", pt_seed: "seed", pt_rand: "Random marks (for testing)",
  pt_save: "Save plan", pt_load: "Load plan…",
  confirm_clear_all: "Clear all {n} marks?",
  confirm_copy: "Existing marks in the other layers will be replaced. Continue?",
  confirm_rand: "Random marking replaces the existing {n} marks. Continue?",
  msg_copied: "Marks of {l} (count: {n}) copied to {c} layers.",
  msg_range: "Marked experts: {n}, in layers: {l}.",
  msg_rand: "Random experts marked per layer: {n} (seed: {s}).",
  msg_cleared_layer: "Marks of {l} cleared.", msg_cleared_all: "All marks cleared.",
  msg_loaded: "Plan loaded, marks: {n}.", msg_saved: "Plan downloaded: {f}",
  pl_restored: "Saved plan restored, marks: {n}.",
  range_empty: "Enter a range, e.g. 48-63.", range_bad: "Invalid range: {p}",
  range_out: "Expert numbers must be between 0 and {max}.",
  rand_bad: "The count must be a whole number between 1 and {max}.", seed_bad: "The seed must be a whole number.",
  pl_bad_format: "This is not a MoE Atlas pruning plan.", pl_bad: "Invalid plan file.",
  pl_bad_e: "The plan was made for a model with {a} experts, this one has {b}.",
  pl_no_layer: "Layer {l} of the plan has no experts in this model.",
  pl_bad_id: "Invalid expert id in layer {l} of the plan: {e}",
  pl_too_big: "The plan file is too large.", pl_json: "The file is not valid JSON.", pl_read: "The file cannot be read.",
  pl_other_src: "The plan was made for another source:\n{s}\n\nLayers and expert count match. Load it?",
  export_title: "Export to GGUF", ex_name: "Name", ex_overwrite: "overwrite if it exists",
  ex_full: "full copy (test, empty plan only)", ex_go: "Export", ex_progress: "Export progress",
  ex_ready: "Ready to export: moe-atlas/{name}/{name}.gguf (by default into the LM Studio models folder), keeping {k} experts per layer.",
  ex_ready_copy: "A full copy can be exported as a test: moe-atlas/{name}/{name}.gguf.",
  ex_running: "Export running: {name}",
  ex_no_local: "Only a local GGUF model can be exported; the plan can still be saved.",
  ex_not_uniform: "The plan must be uniform to export (see above).",
  ex_identity: "No expert is marked for removal. For a test, turn on the full copy.",
  ex_bad_name: "Invalid name: start with a letter or digit, then letters, digits, dot, _ or - (at most 80 characters).",
  ex_err: "Export error", ex_done: "Done", ex_identity_done: "full copy",
  ex_path: "File", ex_size: "Size", ex_sha: "SHA-256", ex_k: "Experts / layer",
  // routing measurement (milestone 3)
  meas_title: "Expert usage measurement",
  meas_intro: "Run texts typical of your task (questions, answers, code, chats) through the model: for every layer we measure how often and how strongly each expert is used. The measurement runs locally with LM Studio's llama.cpp engine; the texts are not stored, only the statistics.",
  meas_text_label: "Measurement texts", meas_text_ph: "Paste the texts here. Separate several texts with a line containing only ---.",
  meas_files: "Add files…", meas_file_chip: "{f} · {n} texts", meas_file_chip_one: "{f} · {n} text", meas_file_rm: "Remove: {f}",
  meas_file_big: "{f}: too large (at most 8 MB)", meas_file_err: "{f}: cannot be read", meas_file_empty: "{f}: no text found in it",
  meas_count: "{n} texts · {c} characters (about {t} tokens)", meas_count_one: "{n} text · {c} characters (about {t} tokens)",
  meas_reap: "REAP data too (size of the experts' outputs)", meas_go: "Start measurement", meas_cancel: "Cancel",
  meas_progress: "Measurement progress", meas_engine_ok: "Engine: {l}", meas_engine_wait: "Checking the measurement engine…",
  meas_engine_err: "The measurement engine is not available.",
  meas_no_local: "Only a local GGUF model can be measured.", meas_multi: "Measuring a GGUF split into several files is not supported yet.",
  meas_no_text: "Give at least one text (pasted or from a file).",
  meas_too_much: "At most 4 million characters can be measured at once.",
  meas_ready: "The measurement loads the whole model; for a big model this takes long. A new measurement replaces the model's previous one.",
  meas_other: "A measurement of another model is running: {name}", meas_cancelled: "Measurement cancelled.", meas_err: "Measurement error",
  meas_none: "No measurement for this model yet.", meas_mismatch: "The stored measurement does not match this model.",
  meas_few: "Little data: {a} selections per expert on average. The suggestion is more reliable with more text (at least a few thousand tokens).",
  meas_heat: "Heatmap", meas_summary: "Measured: {d} · {n} texts · {tok} tokens · {s} s ({r} tokens/s)",
  metric_group: "Metric", m_reap: "REAP", m_freq: "Frequency", m_weight: "Weight",
  m_note_reap: "REAP: the expert's average contribution when it is chosen (gate weight × size of its output). In the REAP paper's experiments this is the best pruning metric.",
  m_note_freq: "Frequency: for how many tokens the router chose the expert.",
  m_note_weight: "Weight: the sum of the gate weights, i.e. frequency and weight together.",
  heat_lo: "little", heat_hi: "much", heat_scale: "{m}, relative to the layer's largest value", heat_rm: "marked for removal",
  heat_canvas: "Heatmap: rows are layers, columns are experts. Click a row to open the layer.",
  heat_tip: "layer {l} · expert #{e}", meas_csv: "Save measurement (CSV)",
  u_count: "chosen by {n} tokens ({p} of the tokens)", u_none: "chosen by no token",
  u_weight: "mean gate weight: {w}", u_reap: "REAP: {r}", u_rank: "rank ({m}): {r} / {e}",
  p_cov: "Routing kept", p_cov_s: "of the measured decisions · worst: {l} {p}",
  pt_sugg: "Measured suggestion, keep / layer", pt_metric: "metric", pt_sugg_go: "Apply suggestion",
  sugg_need: "Run a measurement first (above) to get a measured suggestion.",
  sugg_cov: "{p} of the measured routing is kept (worst layer: {q})",
  sugg_bad: "The number of experts to keep must be an integer from {a} to {b}.",
  confirm_sugg: "The suggestion replaces the existing {n} marks. Continue?",
  meas_too_many: "At most {n} texts can be measured at once (now {m}).",
  meas_busy: "A measurement is already running ({name}), so your texts were not started. Wait for it or cancel it, then start again.",
  meas_busy_done: "The other measurement has ended. Your texts have not been measured yet: start the measurement again.",
  meas_attached: "A measurement started earlier is running: {name}. You can follow or cancel it here.",
  meas_gone: "The model is no longer in the server's memory; load it again to see its measurement.",
  meas_mtp: "{l}: MTP layer. The engine does not run it in normal text generation, so it has no measurement; there the suggestion keeps the lowest-numbered experts. This can only affect speculative (MTP) decoding.",
  meas_short: "Warning: these layers saw fewer tokens than the texts have: {l}. Their ranking is less reliable.",
  meas_loading: "loading the model", meas_prog: "measuring: {d} / {n} tokens", meas_prog_rate: " ({r} tokens/s)",
  meas_file_shape: "{f}: valid JSON, but no text in a known shape (text, content, messages, conversations, prompt + completion)",
  meas_file_json: "{f}: not valid JSON", meas_file_skip: "{f}: {n} records skipped (not JSON or unknown shape)",
  meas_file_enc: "{f}: not UTF-8; read as Central European (Windows-1250) text",
  heat_mtp: "MTP layer: no measurement (the engine does not run it in normal text generation)",
  sugg_mtp: " · MTP layer without measurement: {l}",
  meas_err_of: "Measurement error ({name})", confirm_cancel_other: "This measurement was not started in this window ({name}). Cancel it anyway?",
  eng_platform: "Measuring works only on Windows for now, with LM Studio's CPU engine.",
  eng_no_engine: "LM Studio's llama.cpp CPU engine was not found (LM Studio → Runtime: install the \u201cCPU llama.cpp\u201d engine).",
  eng_no_dll: "llama.dll is missing or unreadable in LM Studio's engine folder (LM Studio → Runtime: reinstall the \u201cCPU llama.cpp\u201d engine).",
  eng_no_dll_env: "The MOEATLAS_LLAMA_DIR folder ({dir}) has no readable llama.dll.",
  eng_unverified: "The LM Studio engine version found ({names}) has not been verified for measuring yet.",
  msg_sugg: "Measured suggestion applied: {k} experts kept per layer ({m}); {p} of the measured routing is kept.",
  dur_s: "{n} s", dur_m: "{n} min", dur_h: "{n} h",
  ev_title: "Verification",
  ev_intro: "The same texts and prompts run on the original and on the pruned model(s), and quality and speed are compared. It runs locally with LM Studio's engine; the models are loaded one after the other, never at the same time.",
  ev_scope: "In this step single-file models that fit in this machine's memory can be compared (OLMoE trial). This is not enough for GLM-5.3 yet.",
  ev_cands_label: "Models to compare (at most 4)", ev_refresh: "Refresh list",
  ev_ref: "Original: {f} · {e} experts/layer ({k} active) · {s}", ev_cand_info: "· {e} experts/layer · {s} · {d}", ev_export: "export",
  ev_cands_wait: "Loading the list of models…", ev_cands_err: "The list of models cannot be loaded.",
  ev_no_cands: "No comparable model: export a pruned version above (Export to GGUF), or put another GGUF of this same model into LM Studio's models folder.",
  ev_text_label: "Evaluation texts (from your task)",
  ev_text_ph: "Paste the evaluation texts here. Separate several texts with a line containing only ---.",
  ev_text_hint: "Prefer new but similar texts: on the texts used for the measurement a pruned model looks better than it is.",
  ev_control: "Include general control texts in English to measure how pruning affects other tasks",
  ev_prompts_label: "Your own prompts (optional)",
  ev_prompts_ph: "What is 17 * 23? Write only the number.\n=> 391\n---\nNext prompt…\n\nSeparate prompts with a line containing only ---; a line starting with => is an expected word or phrase.",
  ev_samples: "Insert examples", ev_max: "Answer length (tokens)", ev_rerun: "measure earlier results again",
  ev_go: "Start verification", ev_cancel: "Cancel", ev_progress: "Verification progress",
  ev_count: "{n} texts · {c} characters (about {t} tokens) · {p} prompts", ev_count_one: "{n} text · {c} characters (about {t} tokens) · {p} prompts",
  ev_est: "Estimated time: about {d} (models measured before are skipped; a pruned model that talks up to the length limit takes longer).",
  ev_est_long: "Estimated time: about {d}. That is long: fewer texts or prompts make it faster.",
  ev_ready: "On start the original and the selected models are loaded one after the other.",
  ev_no_local: "Only a local GGUF model can be verified.", ev_multi: "Verifying a GGUF split into several files is not supported yet.",
  ev_pick: "Select at least one model to compare.", ev_too_many_cands: "At most {n} models can be compared at once.",
  ev_no_text: "Give at least one evaluation text (pasted or from a file).",
  ev_too_many_texts: "At most {n} evaluation texts can be given.", ev_too_much: "The evaluation texts can have at most 400 thousand characters together.",
  ev_too_many_prompts: "At most {n} prompts can be given.", ev_too_many_expect: "A prompt can have at most {n} => lines.",
  ev_bad_max: "The answer length must be between {a} and {b} tokens.",
  ev_meas_running: "A measurement is running; the verification can start after it.", ev_export_running: "An export is running; the verification can start after it.",
  ev_other_running: "Another task is running; the verification can start after it.",
  ev_st_load: "loading", ev_st_ppl: "perplexity", ev_st_serve: "starting llama-server", ev_st_speed: "speed test",
  ev_st_answers: "answers", ev_st_done: "done", ev_tokens: "{d} / {n} tokens", ev_eta: "about {d} left",
  ev_busy: "A verification is already running ({name}), so your settings were not started. Wait for it or cancel it, then start again.",
  ev_busy_done: "The other verification has ended. Your settings have not run yet: start again.",
  ev_attached: "A verification started earlier is running: {name}. You can follow or cancel it here.",
  ev_other: "A verification of another model is running: {name}",
  confirm_cancel_eval: "This verification was not started in this window ({name}). Cancel it anyway?",
  ev_err: "Verification error", ev_err_of: "Verification error ({name})", ev_cancelled: "Verification cancelled.",
  ev_none: "No verification for this model yet.", ev_gone: "The model is no longer in the server's memory; load it again to verify.",
  ev_results: "Result",
  ev_summary: "Verified: {d} · {n} texts · {p} prompts · answers up to {m} tokens · {e} · CPU, {th} threads",
  ev_live: "In progress: the rows of finished models are shown already.",
  ev_stopped_c: "Cancelled during model {k} of {n}: only the finished rows are shown.",
  ev_summary_live: "Started: {d} · {n} texts · {p} prompts · answers up to {m} tokens",
  ev_prev: "The result below is from the previous verification; the new rows appear as the models finish.",
  ev_busy_cpu: "During the speed tests marked ⚠ other programs used the processor too, so the speed there may be lower than the real one. Run the verification again when the machine is idle: for these models only the speed and the answers are measured again.",
  ev_disturbed: "⚠ other programs used {p} of the processor during the test",
  ev_mem_upper: "upper bound: file size + own allocation, because the engine gave no memory breakdown. If it is over the machine memory, the model may still fit.",
  ev_reasoning_only: "reasoning only, no answer",
  ev_err_serve: "the speed and answer test failed: {e}",
  ev_model_info: "{s}{d} · {e} experts/layer",
  ev_stopped_e: "Stopped after model {k} of {n}: {err}",
  ev_overlap_all: "All {n} evaluation texts were also in the measurement: the Task column is too optimistic. Give new texts.",
  ev_overlap_some: "{k} of {n} evaluation texts were also in the measurement: the Task column shows only the {m} new texts.",
  ev_overlap_some_unknown: "{k} of {n} evaluation texts were also in the measurement, so the Task column shows the other {m} texts. The texts of an earlier measurement are not known, though (it was made by an older version, its file is unreadable, or the history is too long): if a pruned model was made from it, some of these may have been in it too, and then the Task column is too optimistic.",
  ev_refresh_failed: "measuring the server stage again failed, the earlier result is shown: {e}",
  ev_overlap_unknown: "The texts of an earlier measurement are not known (it was made by an older version, its file is unreadable, or the history is too long), so it is unknown whether these texts were in it. If a pruned model was made from that measurement and you gave the same texts, the Task column is too optimistic.",
  ev_changed: "Changed or gone since the verification: {f}. The result no longer holds for it.",
  ev_few_prompts: "Fewer than {n} prompts: the number of correct answers cannot reliably separate the models.",
  ev_h_model: "Model", ev_h_task: "Task", ev_h_task_new: "Task (new texts)", ev_h_task_rest: "Task (other texts)",
  ev_h_en: "Control (English)", ev_h_hu: "Control (Hungarian)", ev_h_agree: "Agreement", ev_h_kl: "KL", ev_h_ans: "Own prompts",
  ev_h_speed: "CPU speed", ev_h_mem: "Memory",
  ev_h_task_tip: "Perplexity on the evaluation texts (lower is better). For the original its value, for the others the change from the original, with the 90% uncertainty band below.",
  ev_h_ctrl_tip: "The same on general text: what the pruned model loses outside its task.",
  ev_h_agree_tip: "At how many points of the task texts it picks the same next token as the original.",
  ev_h_kl_tip: "How far the next-token probability distribution is from the original's (nats/token, on task texts). 0 = identical.",
  ev_h_speed_tip: "Prompt processing / generation, tokens/s: median of 3 runs after a warm-up run. CPU only (avx2), not LM Studio's GPU speed. When the model fits in memory and as many experts are active, pruning mostly saves memory; the speed barely changes, and small differences come from the machine's load.",
  ev_h_mem_tip: "Estimated memory need: the peak of the run's own allocation (repacked weights, 4096-token KV cache, buffers) + the weights read straight from the file. ✓ = fits in this machine's memory.",
  ev_ref_chip: "original", ev_cached: "earlier measurement: {d}",
  ev_noise: "The band includes zero: cannot be told apart from the original.", ev_no_band: "too little data for a band",
  ev_ppl_tip: "perplexity: {p} ({n} tokens)", ev_kl_tip: "estimate: {k} · lower bound: {b} · top-32 coverage: {c}",
  ev_band_tip: "90% band: {a} … {b}", ev_tokens_differ: "Different tokenization: this model cannot be compared token by token with the original.",
  ev_ans_count: "{p}/{c} correct", ev_ans_cut: "{n} cut off", ev_ans_fail: "{n} failed", ev_ans_none: "no expectations",
  ev_fits: "fits", ev_nofit: "does not fit", ev_fit_unknown: "not sure",
  ev_mem_tip: "own allocation {p} + weights read from the file {f} · file size {s} · machine memory {m}",
  ev_speed_tip: "prompt {a}–{b} · generation {c}–{d} tokens/s ({n} runs) · answer generation: {e} tokens/s",
  ev_answers: "Answers side by side", ev_h_prompt: "Prompt", ev_expect: "expected: {e}",
  ev_ok: "correct", ev_bad: "wrong", ev_cut: "cut off, undecided", ev_ans_err: "error", ev_truncated: "(cut at the length limit)",
  ev_worst: "{m}: texts that got worst:", ev_json: "Save result (JSON)", ev_err_row: "error: {e}",
  ev_key: "How to read: the Task and Control columns are the change of perplexity from the original (lower is better; a few % can already be noticeable). Agreement 100% and KL 0 mean the same behaviour as the original. The ≈ sign and a faded number: the difference is within the measurement noise. CPU speed means a real difference only when the gap is large. A “correct” answer only means that the expected words occur in it: read the answers too.",
  meas_eval_running: "A verification is running; the measurement can start after it (or cancel the verification below).",
  ex_eval_running: "A verification is running; the export can start after it (or cancel the verification below).",
  // milestone 5: split export, imatrix import, pruning curve
  ex_full_merge: "merge into one file (empty plan only)",
  ex_ready_merge: "The {n}-part model can be merged into one file: moe-atlas/{name}/{name}.gguf.",
  ex_split_note: " The {n}-part model becomes a single file.",
  ex_identity_merge: "No expert is marked for removal. To merge the parts, turn on the merge.",
  ex_merge_done: "merged into one file",
  imx_title: "Measurement from an imatrix file",
  imx_intro: "Makers of quantized GGUFs measure an imatrix with a general calibration text. It tells how often the router chose each expert, without downloading or running the model. It is not a measurement of your task, but a good starting point.",
  imx_auto: "Load the quantizer's imatrix", imx_auto_wait: "Looking for the imatrix…",
  imx_auto_info: "{file} · calibration: {dataset}, {chunks} chunks · ~1 KB download per layer",
  imx_auto_local: "{file} · calibration: {dataset}, {chunks} chunks · local file next to the model",
  imx_auto_none: "No imatrix to load automatically: {reason}.", imx_unknown: "unknown",
  imx_src: "File or link", imx_src_ph: "C:\\...\\imatrix.gguf or https://huggingface.co/…/resolve/main/imatrix.gguf",
  imx_go: "Load",
  imx_act: "activity too (ffn_down in_sum2; about 2 MB per layer for a remote file)",
  imx_act_size: "activity too (ffn_down in_sum2; about {l} per layer for a remote file, about {s} in total for this model)",
  imx_progress: "imatrix loading progress", imx_running: "loading imatrix: {name}",
  imx_head: "reading the imatrix header", imx_prog: "reading the imatrix: {d} / {n}",
  imx_err: "imatrix error", imx_err_of: "imatrix error ({name})", imx_cancelled: "imatrix loading cancelled.",
  imx_no_src: "Give a local file with its full path, or a huggingface.co download link.",
  imx_busy_meas: "A measurement of this model is running; the imatrix can be loaded after it.",
  imx_attached: "An imatrix load started earlier is running: {name}. You can follow or cancel it here.",
  imx_ready: "Only the expert part is read; the model does not run. The result becomes the model's measurement (it replaces the previous one).",
  imx_replace: "The imatrix replaces the model's existing measurement ({d}, {n} texts). The old measurement cannot be restored. Continue?",
  imx_summary: "Source: imatrix · {dataset} · ~{tok} tokens · {file}",
  imx_note: "An imatrix only shows how often each expert was chosen (and, on request, its activity); it has no REAP or weight data. It was made on a general calibration text, not on your task: the expert usage on your texts can differ.",
  m_act: "Activity",
  m_note_act: "Activity: the mean square of the expert's internal activation per selection (ffn_down input, from the imatrix).",
  m_none: "This measurement has no such data.", u_act: "activity: {a}",
  meas_imx_running: "An imatrix of this model is loading; the measurement can start after it.",
  cv_title: "Pruning curve",
  cv_intro: "How the model degrades as fewer experts are kept per layer. KL divergence shows how far the next-token distribution moves from the original (lower is better). Top-1 agreement shows at what share of positions it picks the same token (higher is better). The data comes from a results.json that python -m moeatlas curve makes from llama-perplexity logs (run on any machine), and from the app's own verification (the local verification series).",
  cv_load: "Load results.json…", cv_clear: "Remove", cv_table: "Table",
  cv_empty: "No result yet. Run llama-perplexity in KL-divergence mode (logs/base.log with the original model, logs/kld-<series>-k<K>.log with each pruned version), then python -m moeatlas curve --logs logs -o results.json, and load the results.json here. The pruned candidates of the local verification (if any) appear by themselves.",
  cv_kld: "Mean KL divergence", cv_top1: "Top-1 agreement (%)", cv_x: "experts kept (K)",
  cv_kld_aria: "Mean KL divergence against the number of experts kept, on a log scale. The numbers are available with the Table button.",
  cv_top1_aria: "Top-1 agreement in percent against the number of experts kept. The numbers are available with the Table button.",
  cv_s_task: "Task", cv_s_general: "General", cv_s_blind: "Blind", cv_s_verify: "Real export", cv_s_local: "local verification",
  cv_tip_kld: "KLD: {v}", cv_tip_top1: "top-1: {v}", cv_tip_ppl: "PPL ratio: {v}",
  cv_base: "Base PPL: {p}", cv_set_ctx: "ctx {c}", cv_set_tok: "{n} evaluation tokens", cv_set_virtual: "virtual pruning",
  cv_set_real: "real pruning", cv_set_build: "llama.cpp {b}", cv_set_machine: "machine: {m}", cv_created: "made: {d}",
  cv_h_series: "Series", cv_h_kld: "KLD mean", cv_h_med: "KLD median", cv_h_p99: "KLD p99", cv_h_top1: "Top-1",
  cv_h_ppl: "PPL", cv_h_ratio: "PPL ratio", cv_h_time: "Time",
  cv_loaded: "Loaded: {n} points.", cv_too_big: "The file is too large (at most 4 MB).", cv_json: "The file is not valid JSON.",
  cv_object: "The file must contain a JSON object.",
  cv_read: "The file cannot be read.", cv_err: "The result cannot be loaded: {e}", cv_removed: "Result removed.",
  cv_confirm_clear: "Remove the loaded result of this model?",
  cv_other_repo: "Warning: the result was made for another repository ({r}).", cv_base_err: "The base run failed: {e}",
};
const CATS = ["experts", "shared", "router", "attention", "dense_ffn", "embed", "norm", "vision", "other"];

// ---------- browser storage (may be blocked: every access is guarded) ----------
function storeGet(store, k) { try { return window[store].getItem(k); } catch { return null; } }
function storeSet(store, k, v) { try { window[store].setItem(k, v); } catch { /* storage blocked or full */ } }
function storeDel(store, k) { try { window[store].removeItem(k); } catch { /* storage blocked */ } }
const LOADED_KEY = "moeatlas.loaded";
const PLAN_KEY = "moeatlas.plan:";      // + model key; the pruning plan of that model (localStorage)
const PLAN_FORMAT = "moeatlas-plan/1";
const PLAN_FILE_MAX = 4 << 20;          // largest plan file accepted by "load plan"
// Keys this tab has loaded; only these (and preset ids) may auto-load from the URL hash.
function loadedKeys() {
  try {
    const a = JSON.parse(storeGet("sessionStorage", LOADED_KEY) || "[]");
    return Array.isArray(a) ? a.filter((x) => typeof x === "string") : [];
  } catch { return []; }
}
function rememberKey(k) {
  const a = loadedKeys().filter((x) => x !== k);
  a.push(k);
  storeSet("sessionStorage", LOADED_KEY, JSON.stringify(a.slice(-20)));
}

const S = { mode: "params", key: null, model: null,
            layer: null, sel: null, pinned: null, showAllTensors: false, presets: null, presetsFilled: false,
            loading: false, loadToken: 0, layerToken: 0,
            status: null,                   // {frac, msg, key} while a load runs; key = UI text, msg = server text
            error: "",                      // last load error, exactly as the server sent it
            detail: { key: "pick_layer" },  // content of #detail-empty: {key} or {key: "error", msg, notLoaded}
            gridMode: "inspect",            // expert grid: "inspect" (click pins) or "prune" (click marks)
            plan: new Map(),                // layer index -> Set of expert ids marked for removal (no empty sets)
            planMsg: null,                  // feedback of the plan tools: {key, vars, err} or {raw, err}
            nameDirty: false,               // the user typed an export name: stop filling in the default
            exp: { running: false, token: 0, frac: 0, msg: "", name: "", result: null, error: "", notLoaded: false },
            engine: null,                   // /api/engine: {ok, label} or {ok: false, error}
            // routing measurement: data = server record {key, created, n_texts, result}; files = added text files
            // notice: "" | "busy" (our start was refused: another run) | "attached" (following a run started elsewhere)
            meas: { data: null, loadToken: 0, metric: "reap", files: [], fileMsg: "", running: false, token: 0, job: null,
                    cancelling: false, frac: 0, msg: "", error: "", errorKey: null, errorName: "", notice: "", gone: false,
                    runKey: null, runName: "", geo: null, ownFocus: false },
            // verification: data = server record; cands = /api/eval/candidates; sel = ticked candidate ids;
            // touched = the user changed the ticks (no automatic preselection any more)
            ev: { data: null, loadToken: 0, cands: null, candErr: "", candToken: 0, sel: new Set(), touched: false,
                  files: [], fileMsg: "", running: false, token: 0, job: null, cancelling: false, frac: 0, step: null,
                  eta: null, error: "", errorKey: null, errorName: "", notice: "", gone: false, runKey: null, runName: "",
                  ownFocus: false },
            // imatrix import: auto = /api/imatrix/auto of the shown model; key/name = the model being imported
            imx: { auto: null, autoToken: 0, running: false, token: 0, job: null, key: null, name: "", frac: 0, msg: "",
                   cancelling: false, error: "", errorKey: null, errorName: "", notice: "", ownFocus: false },
            // pruning curve: doc = stored results.json of the shown model
            curve: { doc: null, loadToken: 0, msg: "", err: false, table: false, busy: false } };

const $ = (id) => document.getElementById(id);
const LOCALE = "en-US";
function t(k, vars) {
  let s = TEXT[k] || k;
  if (vars) for (const [a, b] of Object.entries(vars)) s = s.split("{" + a + "}").join(String(b));
  return s;
}
// Plural-aware t(): uses "<k>_<form>" (e.g. layer_n_one) when available.
function tn(k, n, vars) {
  let form = "other";
  try { form = new Intl.PluralRules(LOCALE).select(n); } catch { /* old browser */ }
  return t(TEXT[k + "_" + form] !== undefined ? k + "_" + form : k, Object.assign({ n }, vars));
}
function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  if (props) for (const [k, v] of Object.entries(props)) {
    if (v == null) continue;
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else if (k === "style") Object.assign(n.style, v);
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v);
  }
  for (const c of kids.flat(Infinity)) if (c != null) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}
function num(x, d = 1) { return new Intl.NumberFormat(LOCALE, { maximumFractionDigits: d, minimumFractionDigits: 0 }).format(x); }
function sig(x, d = 3) { return Number.isFinite(x) ? new Intl.NumberFormat(LOCALE, { maximumSignificantDigits: d }).format(x) : "–"; }
// Binary sizes (KiB, MiB, GiB): download sizes of imatrix parts are counted that way.
function fmtBin(b) {
  if (!Number.isFinite(b)) return "–";
  if (b >= 2 ** 30) return num(b / 2 ** 30, 1) + " GiB";
  if (b >= 2 ** 20) return num(b / 2 ** 20, b >= 100 * 2 ** 20 ? 0 : 1) + " MiB";
  return num(b / 1024, 0) + " KiB";
}
function fmtParams(p) {
  if (p == null) return "–";
  if (p >= 1e12) return num(p / 1e12, 2) + "T";
  if (p >= 1e9) return num(p / 1e9, 2) + "B";
  if (p >= 1e6) return num(p / 1e6, 2) + "M";
  if (p >= 1e3) return num(p / 1e3, 1) + "k";
  return num(p, 0);
}
function fmtBytes(b) {
  if (b == null) return "–";
  if (b >= 1e12) return num(b / 1e12, 2) + " TB";
  if (b >= 1e9) return num(b / 1e9, 2) + " GB";
  if (b >= 1e6) return num(b / 1e6, 2) + " MB";
  if (b >= 1e3) return num(b / 1e3, 1) + " kB";
  return num(b, 0) + " B";
}
function pct(a, b) {
  if (a == null || !b) return "–";
  const v = (100 * a) / b;
  if (v > 0 && v < 0.1) return new Intl.NumberFormat(LOCALE, { maximumSignificantDigits: 2 }).format(v) + "%";
  return num(v, 1) + "%";
}
const catColor = (c) => `var(--c-${c})`;
const val = (o) => (S.mode === "params" ? o.params : o.bytes);

async function api(path, opts) {
  const r = await fetch(path, opts);
  let j = null;
  try { j = await r.json(); } catch { /* non-JSON */ }
  if (!r.ok) {
    const err = new Error((j && j.error) || `HTTP ${r.status}`);
    err.status = r.status;
    err.code = j && typeof j.code === "string" ? j.code : null;
    err.body = j;
    throw err;
  }
  return j;
}

function modelNotLoaded(error) {
  return error.status === 404 && (error.code === "not_loaded" || error.message === "Model is not loaded");
}

// ---------- presets ----------
async function loadPresets() {
  try { S.presets = await api("/api/presets"); } catch (e) { S.presets = null; showError(e.message); }
  if (!S.presets || typeof S.presets !== "object") S.presets = { remote: [], local: [] };
  fillPresets();
}
// After an export: the new file may now be among the local models. Keeps the old list on failure.
async function refreshPresets() {
  try {
    const p = await api("/api/presets");
    if (p && typeof p === "object") { S.presets = p; fillPresets(); }
  } catch { /* keep the current list */ }
}
function presetText(p) {
  const out = [p.label_en || p.label || p.id];
  if (typeof p.size === "number") {  // local presets: size in bytes, formatted here
    out.push((p.parts > 1 ? tn("parts_n", p.parts) + ", " : "") + fmtBytes(p.size));
  }
  const note = p.note_en || p.note;
  if (note) out.push(note);
  return out.join(" · ");
}
function fillPresets() {
  const sel = $("preset");
  const keep = sel.value;
  sel.replaceChildren();
  const P = S.presets || { remote: [], local: [] };
  const grp = (label, items) => {
    if (!Array.isArray(items) || !items.length) return;
    sel.append(el("optgroup", { label }, items.map((p) => el("option", { value: p.id, text: presetText(p) }))));
  };
  grp(t("g_remote"), P.remote);
  grp(t("g_local"), P.local);
  sel.append(el("option", { value: "", text: t("g_custom") }));
  if (!S.presets) { sel.value = ""; return; }   // presets not arrived yet
  if (S.presetsFilled) { syncPreset(keep); return; }  // refresh: keep the choice, even "custom"
  // First fill: follow #src if it already holds something, else default to the first preset.
  S.presetsFilled = true;
  const src = $("src").value.trim();
  if (src) syncPreset(src);
  else if (sel.options.length > 1) { sel.selectedIndex = 0; $("src").value = sel.value; }
}
function presetIds() {
  const P = S.presets || {};
  return [...(Array.isArray(P.remote) ? P.remote : []), ...(Array.isArray(P.local) ? P.local : [])].map((p) => p.id);
}
function syncPreset(key) {
  const sel = $("preset");
  sel.value = [...sel.options].some((o) => o.value === key) ? key : "";
}

// ---------- status / errors ----------
function showError(msg) { S.error = msg ? String(msg) : ""; renderError(); }
function renderError() {
  const e = $("error");
  e.hidden = !S.error;
  e.textContent = S.error ? t("err_load") + ": " + S.error : "";
}
function setStatus(on, frac, msg, key) {
  S.status = on ? { frac: Number(frac) || 0, msg: msg || "", key: key || null } : null;
  renderStatus();
}
function renderStatus() {
  const st = S.status;
  const p = st ? Math.round(Math.min(1, Math.max(0, st.frac)) * 100) : 0;
  $("status").hidden = !st;
  $("status-fill").style.width = p + "%";
  $("status-bar").setAttribute("aria-valuenow", String(p));
  $("status-text").textContent = st ? (st.key ? t(st.key) : st.msg) : "";
}
function setBusy(on) {
  S.loading = on;
  $("load").disabled = on;
  $("reload").disabled = on;
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- loading ----------
async function startLoad(reload = false) {
  if (S.loading) return;  // one load at a time: the server cannot cancel a running job
  const src = $("src").value.trim();
  if (!src) return;
  const token = ++S.loadToken;
  setBusy(true);
  showError("");
  setStatus(true, 0, "", "job_start");
  try {
    const body = { source: src };
    if (reload) body.reload = true;
    const { job } = await api("/api/load", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (token !== S.loadToken) return;
    let j;
    for (;;) {
      await sleep(400);
      if (token !== S.loadToken) return;
      j = await api("/api/job?id=" + encodeURIComponent(job));
      if (token !== S.loadToken) return;
      if (j.status !== "running") break;
      setStatus(true, j.progress, j.message, j.message ? null : "job_start");
    }
    if (j.status !== "done") throw new Error(j.error || j.status || "?");
    const m = await api("/api/model?key=" + encodeURIComponent(j.key));
    if (token !== S.loadToken) return;
    m._fetched = Number(j.fetched) || 0;
    m._cached = j.cached === true;
    m._local = String(j.key).startsWith("file:");
    const keepDoc = j.key === S.key && S.plan.size ? planDoc() : null;  // reload of the same model
    if (S.meas.data && S.meas.data.key !== j.key) S.meas.data = null;
    if (j.key !== S.key && !S.meas.running) {
      S.meas.notice = "";
      if (S.meas.errorKey !== j.key) S.meas.error = "";  // an error stays with the model it belongs to
    }
    S.meas.gone = false;
    if (j.key !== S.key) {
      // candidates belong to the model; the texts and prompts stay (they describe the task)
      Object.assign(S.ev, { sel: new Set(), touched: false, cands: null, candErr: "" });
      if (!S.ev.running) {
        S.ev.notice = "";
        if (S.ev.errorKey !== j.key) S.ev.error = "";
      }
      S.imx.auto = null;
      if (!S.imx.running) { S.imx.notice = ""; if (S.imx.errorKey !== j.key) S.imx.error = ""; }
      Object.assign(S.curve, { doc: null, msg: "", err: false });
    }
    if (S.ev.data && S.ev.data.key !== j.key) S.ev.data = null;
    S.ev.gone = false;
    S.key = j.key; S.model = m; S.layer = null; S.sel = null; S.pinned = null; S.showAllTensors = false;
    S.layerToken++;  // drop any layer request still in flight for the previous model
    // The pruning plan belongs to the model: restore this model's saved plan, reset the export form.
    let restored = 0;
    if (keepDoc) {
      try { S.plan = parsePlanDoc(keepDoc); restored = countMarks(); } catch { restored = restorePlan(); }
      savePlan();
    } else restored = restorePlan();
    S.planMsg = restored && !keepDoc ? { key: "pl_restored", vars: { n: restored } } : null;
    S.nameDirty = false;
    $("ex-name").value = ""; $("ex-full").checked = false;
    if (!S.exp.running) { S.exp.result = null; S.exp.error = ""; S.exp.notLoaded = false; }
    $("detail").hidden = true; $("tip").hidden = true; $("detail-empty").hidden = false;
    setDetail({ key: m.layers.length ? "pick_layer" : "no_layers" });
    rememberKey(j.key);
    history.replaceState(null, "", "#src=" + encodeURIComponent(j.key));
    if ($("src").value.trim() === src) syncPreset(j.key);  // the user may have picked another source meanwhile
    setStatus(false);
    renderModel();
    if (expertLayers().length) {
      loadMeasure(j.key); refreshEngine(); loadEval(j.key); loadEvCands(j.key); loadImxAuto(j.key); loadCurve(j.key);
    }
    const first = m.layers.find((L) => L.kind === "moe") || m.layers[0];
    if (first) selectLayer(first.index);
  } catch (e) {
    if (token === S.loadToken) { setStatus(false); showError(e.message); }
  } finally {
    if (token === S.loadToken) setBusy(false);
  }
}
function reloadCurrentModel() {
  if (!S.key || S.loading) return;
  $("src").value = S.key;
  syncPreset(S.key);
  startLoad();
}

// ---------- model ----------
function card(k, v, s, s2) {
  return el("div", { class: "card" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: v, title: v }),
    s ? el("div", { class: "s", text: s, title: s }) : null, s2 ? el("div", { class: "s", text: s2, title: s2 }) : null);
}
function fetchedNote(m) {
  if (m._fetched > 0) return t("s_downloaded", { b: fmtBytes(m._fetched) });
  if (m._cached) return t("s_from_cache");
  return m._local ? t("s_local") : "";
}

function renderModel() {
  const m = S.model, c = m.config || {};
  $("main").hidden = false;
  const kinds = { dense: 0, moe: 0, mtp: 0 };
  m.layers.forEach((L) => { kinds[L.kind] = (kinds[L.kind] || 0) + 1; });
  const fmt = m.format === "safetensors" ? t("st") : t("gg");
  const name = c.name || c.arch || "?";
  const nFiles = (m.files || []).length;
  const fileSize = (m.files || []).reduce((a, f) => a + (f.size || 0), 0) || m.total_bytes;
  const totalSub = [c.hidden_size ? "d=" + c.hidden_size : "", c.vocab ? t("vocab") + " " + num(c.vocab, 0) : ""].filter(Boolean).join(" · ");
  $("cards").replaceChildren(
    card(t("c_arch"), c.model_type || name, [c.name, c.arch !== c.model_type ? c.arch : null, fmt, c.size_label].filter(Boolean).join(" · ")),
    card(t("c_total"), fmtParams(m.total_params), totalSub),
    card(t("c_active"), fmtParams(m.active_params),
      m.active_params == null ? t("s_active_unknown") : t("s_active", { p: pct(m.active_params, m.total_params) })),
    card(t("c_layers"), String(m.layers.length), t("s_layers", { d: kinds.dense, m: kinds.moe, t: kinds.mtp })),
    card(t("c_experts"), c.n_experts ? String(c.n_experts) : "–", c.n_experts ? t("s_experts", { k: c.top_k ?? "?", s: c.n_shared ?? 0 }) : ""),
    card(t("c_size"), fmtBytes(fileSize), tn("s_size", nFiles, { f: fmt })),
    card(t("c_fetched"), fmtBytes(m.header_bytes), t("s_fetched", { p: pct(m.header_bytes, fileSize) }), fetchedNote(m)),
  );
  renderCatbar();
  renderLayerList();
  renderGlobal();
  renderFiles();
  renderMeas();
  renderPlan();
  renderEval();
  renderCurve();
}

function renderCatbar() {
  const tot = S.model.totals, sum = CATS.reduce((a, c) => a + val(tot[c]), 0) || 1;
  const bar = $("catbar"), leg = $("catlegend");
  bar.replaceChildren(); leg.replaceChildren();
  for (const c of CATS) {
    const v = val(tot[c]);
    if (!v) continue;
    const label = `${t("cat_" + c)}: ${S.mode === "params" ? fmtParams(v) : fmtBytes(v)} (${pct(v, sum)})`;
    bar.append(el("div", { style: { width: (100 * v) / sum + "%", background: catColor(c) }, title: label }));
    leg.append(el("span", null, el("i", { style: { background: catColor(c) } }), label));
  }
  for (const [id, mode] of [["by-params", "params"], ["by-bytes", "bytes"]]) {
    $(id).classList.toggle("on", S.mode === mode);
    $(id).setAttribute("aria-pressed", String(S.mode === mode));
  }
}

function renderLayerList() {
  const list = $("layer-list"), L = S.model.layers;
  const max = Math.max(1, ...L.map((x) => val(x)));
  const withRm = L.some((x) => x.n_experts > 0);  // extra column: experts marked for removal
  list.classList.toggle("with-rm", withRm);
  $("layer-count").textContent = tn("layer_n", L.length);
  list.replaceChildren(...L.map((x) => {
    const segs = CATS.filter((c) => val(x.by_cat[c])).map((c) =>
      el("div", { style: { width: (100 * val(x.by_cat[c])) / max + "%", background: catColor(c) } }));
    return el("div", { class: "lrow" + (S.sel === x.index ? " sel" : ""), "data-i": x.index, role: "button", tabindex: "0",
      "aria-current": S.sel === x.index ? "true" : null,
      title: `${t("layer")} ${x.index} · ${fmtParams(x.params)} · ${fmtBytes(x.bytes)}`,
      onclick: () => selectLayer(x.index),
      onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectLayer(x.index); } } },
      el("span", { class: "idx", text: "#" + x.index }),
      el("span", { class: "badge b-" + x.kind, text: t("k_" + x.kind) }),
      el("div", { class: "lbar" }, segs),
      withRm ? fillRm(el("span", { class: "rm" }), x.n_experts > 0 ? nMarks(x.index) : 0) : null,
      el("span", { class: "sz", text: S.mode === "params" ? fmtParams(x.params) : fmtBytes(x.bytes) }));
  }));
}
function fillRm(span, n) {
  span.textContent = n ? "−" + n : "";
  if (n) span.title = t("rm_title", { n }); else span.removeAttribute("title");
  return span;
}

function tensorRow(r) {
  return el("tr", null,
    el("td", { class: "name", text: r.name }),
    el("td", null, el("span", { class: "dot", style: { background: catColor(r.cat) } }), t("cat_" + r.cat)),
    el("td", { text: r.dtype }),
    el("td", { text: "[" + (r.shape || []).join(", ") + "]" }),
    el("td", { class: "num", text: r.params ? fmtParams(r.params) : "–" }),
    el("td", { class: "num", text: fmtBytes(r.bytes) }),
    el("td", { text: r.file || "" }));
}
function renderGlobal() { $("g-table").tBodies[0].replaceChildren(...S.model.global.tensors.map(tensorRow)); }
function renderFiles() {
  const f = S.model.files || [];
  const tot = f.reduce((a, x) => a + (x.size || 0), 0);
  $("files-note").textContent = tn("files_note", f.length, { s: fmtBytes(tot) });
  const shown = f.length > 40 ? [...f.slice(0, 20), { name: "…", size: null }, ...f.slice(-10)] : f;
  $("files").replaceChildren(...shown.map((x) => el("span", { title: x.size ? fmtBytes(x.size) : "", text: x.name })));
}

// ---------- layer detail ----------
function setDetail(d) { S.detail = d; renderDetailEmpty(); }
function renderDetailEmpty() {
  const box = $("detail-empty"), d = S.detail || { key: "pick_layer" };
  if (d.key !== "error") { box.textContent = t(d.key); return; }
  const kids = [t("err_layer") + ": " + d.msg];
  if (d.notLoaded && S.key) kids.push(" ", el("button", { type: "button", text: t("reload_model"), onclick: reloadCurrentModel }));
  box.replaceChildren(...kids);
}

async function selectLayer(i) {
  S.sel = i; S.pinned = null; S.showAllTensors = false; S.layer = null;
  document.querySelectorAll(".lrow").forEach((r) => {
    const on = Number(r.dataset.i) === i;
    r.classList.toggle("sel", on);
    if (on) r.setAttribute("aria-current", "true"); else r.removeAttribute("aria-current");
  });
  const token = ++S.layerToken;
  drawHeat();
  $("detail").hidden = true; $("tip").hidden = true; $("detail-empty").hidden = false;
  setDetail({ key: "loading_layer" });
  renderPlanTools();  // the "current layer" tools are unavailable until the layer arrives
  try {
    const L = await api(`/api/layer?key=${encodeURIComponent(S.key)}&i=${i}`);
    if (token !== S.layerToken) return;
    S.layer = L;
    S.detail = { key: "pick_layer" };
    renderLayer();
  } catch (e) {
    if (token !== S.layerToken) return;
    // The server lost the model (restart or LRU eviction), offer a reload.
    setDetail({ key: "error", msg: e.message, notLoaded: modelNotLoaded(e) });
  }
}

function renderLayer() {
  const L = S.layer, m = S.model;
  $("detail-empty").hidden = true; $("detail").hidden = false;
  $("d-title").textContent = `${t("layer")} ${L.index}`;
  $("d-sub").textContent = t("k_" + L.kind) + (L.n_experts ? ` · ${L.n_experts} × ${t("cat_experts")}` : "");
  const per = L.experts[0];
  const mini = [
    card(t("d_params"), fmtParams(L.params)), card(t("d_size"), fmtBytes(L.bytes)),
    card(t("d_attn"), fmtParams(L.by_cat.attention.params), fmtBytes(L.by_cat.attention.bytes)),
  ];
  if (L.n_experts) {
    mini.push(card(t("d_experts"), String(L.n_experts), `top-${(m.config || {}).top_k ?? "?"}`));
    if (per) mini.push(card(t("d_per_expert"), fmtParams(per.params), fmtBytes(per.bytes)));
    mini.push(card(t("d_router"), fmtParams(L.by_cat.router.params), fmtBytes(L.by_cat.router.bytes)));
  }
  $("d-stats").replaceChildren(...mini);
  renderGrid();
  renderTensorTable();
  renderPlanTools();
}

function renderModeToggle() {
  for (const [id, mode] of [["mode-inspect", "inspect"], ["mode-prune", "prune"]]) {
    $(id).classList.toggle("on", S.gridMode === mode);
    $(id).setAttribute("aria-pressed", String(S.gridMode === mode));
  }
}
function setGridMode(mode) {
  S.gridMode = mode === "prune" ? "prune" : "inspect";
  renderModeToggle();
  if (S.layer) renderGrid();
}

function renderGrid() {
  const L = S.layer, g = $("d-grid"), hint = $("d-hint"), prune = S.gridMode === "prune";
  $("d-expert").hidden = true; $("tip").hidden = true;
  renderModeToggle();
  if (!L.n_experts || !L.experts.length) {
    S.pinned = null;
    g.replaceChildren(el("p", { class: "muted small", text: t("no_experts") }));
    g.style.gridTemplateColumns = "1fr";
    g.style.maxWidth = "";
    g.classList.remove("prune");
    g.setAttribute("aria-label", t("experts_title"));
    hint.hidden = true;
    $("mode-toggle").hidden = true;
    $("d-heat").hidden = true;
    renderLayerPlanNote();
    return;
  }
  $("mode-toggle").hidden = false;
  hint.hidden = false;
  hint.textContent = t(prune ? "prune_hint" : "experts_hint");
  g.classList.toggle("prune", prune);
  g.setAttribute("aria-label", t(prune ? "grid_prune" : "experts_title"));
  const cols = Math.min(32, Math.ceil(Math.sqrt(L.experts.length)));
  g.dataset.cols = cols;
  g.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
  g.style.maxWidth = cols * 21 + "px";
  // Keep the pinned expert across re-renders (language switch); drop it if this layer lacks it.
  const pinned = S.pinned != null ? expertById(S.pinned) : null;
  if (!pinned) S.pinned = null;
  const marks = S.plan.get(L.index);
  const focusId = pinned ? pinned.id : L.experts[0].id;  // roving tabindex: one tab stop for the grid
  g.replaceChildren(...L.experts.map((e) => {
    const on = !!pinned && e.id === pinned.id, rm = !!marks && marks.has(e.id);
    // aria-pressed follows what a click does in the current mode: pin (inspect) or removal mark (prune)
    return el("div", { class: "cell" + (on ? " pin" : "") + (rm ? " rm" : ""), "data-id": e.id, role: "button",
      tabindex: e.id === focusId ? "0" : "-1", "aria-label": cellLabel(e.id, rm), "aria-pressed": String(prune ? rm : on) });
  }));
  if (pinned) showExpert(pinned);
  paintHeat();
  renderLayerPlanNote();
}
function cellLabel(id, rm) { return t("e_title", { id }) + (rm ? " · " + t("marked") : ""); }
function isMarked(id) { const s = S.layer ? S.plan.get(S.layer.index) : null; return !!s && s.has(id); }
function renderLayerPlanNote() {
  const box = $("d-plan-note"), L = S.layer;
  if (!L || !L.n_experts) { box.hidden = true; return; }
  const n = nMarks(L.index);
  box.hidden = !n && S.gridMode !== "prune";
  box.classList.toggle("has-marks", n > 0);
  box.textContent = n ? t("layer_marks", { n, k: L.n_experts - n }) : t("layer_marks_none");
}

function shortName(n, id) {
  const m = n.match(new RegExp("\\.experts\\." + id + "\\.(.+)$"));
  return m ? "…" + m[1] : n;
}
function expertById(id) { return S.layer ? S.layer.experts.find((e) => e.id === id) : undefined; }
function expertTip(e) {
  return el("div", null, el("b", { text: t("e_title", { id: e.id }) }),
    el("div", { text: `${fmtParams(e.params)} ${t("e_params")} · ${fmtBytes(e.bytes)}` }),
    el("div", { class: "muted", text: `${e.ranges.length} × ${t("e_tensor")} · ${e.ranges[0] ? e.ranges[0][0] : ""}` }),
    S.layer ? usageLines(S.layer.index, e.id).map((s) => el("div", { class: "tip-use", text: s })) : null,
    isMarked(e.id) ? el("div", { class: "tip-rm", text: t("marked") }) : null);
}
function showExpert(e) {
  const box = $("d-expert");
  box.hidden = false;
  box.replaceChildren(el("b", { text: t("e_title", { id: e.id }) + ` · ${fmtParams(e.params)} ${t("e_params")} · ${fmtBytes(e.bytes)}` }),
    el("div", { class: "muted small", text: t("e_ranges") }),
    el("table", null,
      el("thead", null, el("tr", null, [t("e_tensor"), t("e_file"), t("e_offset"), t("e_len")].map((h, i) => el("th", { class: i > 1 ? "num" : null, text: h })))),
      el("tbody", null, [...e.ranges].sort((a, b) => a[0].localeCompare(b[0]) || a[1] - b[1]).map((r) => el("tr", null,
        el("td", { class: "name", title: r[3], text: shortName(r[3], e.id) }), el("td", { text: r[0] }),
        el("td", { class: "num", text: num(r[1], 0) }), el("td", { class: "num", text: fmtBytes(r[2]) }))))));
}
function setGridFocus(cell, focus) {
  $("d-grid").querySelectorAll('.cell[tabindex="0"]').forEach((x) => { if (x !== cell) x.tabIndex = -1; });
  cell.tabIndex = 0;
  if (focus) cell.focus();
}
function togglePin(cell) {
  const id = Number(cell.dataset.id), e = expertById(id);
  if (!e) return;
  setGridFocus(cell, false);
  $("d-grid").querySelectorAll(".cell.pin").forEach((x) => { x.classList.remove("pin"); x.setAttribute("aria-pressed", "false"); });
  if (S.pinned === id) { S.pinned = null; $("d-expert").hidden = true; return; }
  S.pinned = id;
  cell.classList.add("pin"); cell.setAttribute("aria-pressed", "true");
  showExpert(e);
}
function toggleMark(cell) {
  const L = S.layer, id = Number(cell.dataset.id);
  if (!L || !expertById(id)) return;
  setGridFocus(cell, false);
  const set = S.plan.get(L.index) || new Set();
  if (set.has(id)) set.delete(id); else set.add(id);
  if (set.size) S.plan.set(L.index, set); else S.plan.delete(L.index);
  S.planMsg = null;
  planChanged();
}
// Click / Enter / Space on a cell: pin in inspect mode, toggle the removal mark in prune mode.
function activateCell(cell) {
  if (S.gridMode === "prune") toggleMark(cell); else togglePin(cell);
  const tip = $("tip"), e = expertById(Number(cell.dataset.id));
  if (!tip.hidden && e) tip.replaceChildren(expertTip(e));
}
function placeTip(x, y) {
  const tip = $("tip");
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - tip.offsetWidth - 8)) + "px";
  tip.style.top = Math.max(8, Math.min(y + 14, innerHeight - tip.offsetHeight - 8)) + "px";
}

function renderTensorTable(refocus) {
  const L = S.layer;
  const exp = L.tensors.filter((r) => r.cat === "experts");
  const hide = exp.length > 12 && !S.showAllTensors;
  const rows = hide ? L.tensors.filter((r) => r.cat !== "experts") : L.tensors;
  $("d-table").tBodies[0].replaceChildren(...rows.map(tensorRow));
  const note = $("d-hidden-note");
  note.replaceChildren();
  if (exp.length > 12) {
    if (hide) note.append(t("hidden_exp", { n: exp.length }), " ");
    const btn = el("button", { type: "button", text: hide ? t("show_all") : t("hide_exp"),
      onclick: () => { S.showAllTensors = hide; renderTensorTable(true); } });
    note.append(btn);
    if (refocus) btn.focus();  // the old button was replaced; keep keyboard focus on the toggle
  }
}

// ---------- pruning plan ----------
// Mirrors moeatlas.prune.normalize_plan: every layer with experts must keep the same count K,
// 1 <= K and K >= top_k. The server validates again; this only drives the UI.
function expertLayers() { return S.model ? S.model.layers.filter((L) => Number.isInteger(L.n_experts) && L.n_experts > 0) : []; }
function modelE() {
  const c = (S.model && S.model.config) || {};
  if (Number.isInteger(c.n_experts) && c.n_experts > 0) return c.n_experts;
  return Math.max(0, ...expertLayers().map((L) => L.n_experts));
}
function topK() { const k = ((S.model && S.model.config) || {}).top_k; return Number.isInteger(k) && k > 0 ? k : null; }
function nMarks(i) { const s = S.plan.get(i); return s ? s.size : 0; }
function countMarks(plan) { let n = 0; for (const s of (plan || S.plan).values()) n += s.size; return n; }
const minus = (n) => (n ? "−" + n : "0");
const layerName = (i) => "#" + i;

const STRUCTURAL = new Set(["groups", "chunks", "legacy"]);  // model kinds that cannot be pruned
// Why the model cannot be pruned; mentions the full copy only when this source can be exported at all.
function structuralText(problem) {
  const m = S.model, copyOk = isLocalGguf(m);   // split sets too: the copy merges them (milestone 5)
  return t("warn_" + problem) + (copyOk ? " " + t("warn_copy_ok") : "");
}
function planStats() {
  const m = S.model;
  const rows = expertLayers().map((L) => ({ L, index: L.index, E: L.n_experts, removed: nMarks(L.index), kept: L.n_experts - nMarks(L.index) }));
  const removed = rows.reduce((a, r) => a + r.removed, 0);
  const uniform = new Set(rows.map((r) => r.kept)).size <= 1;
  const K = rows.length && uniform ? rows[0].kept : null;
  const tk = topK();
  // Size estimate from the summary: removed experts plus their share of the router (same as prune.estimate).
  let dB = 0, dP = 0;
  for (const r of rows) {
    if (!r.removed) continue;
    const rt = (r.L.by_cat && r.L.by_cat.router) || {};
    const rb = rt.bytes || 0, rp = rt.params || 0;
    dB += r.removed * (r.L.expert_bytes || 0) + rb - Math.floor(rb / r.E) * r.kept;
    dP += r.removed * (r.L.expert_params || 0) + rp - Math.floor(rp / r.E) * r.kept;
  }
  const baseB = (m.header_bytes || 0) + (m.total_bytes || 0), baseP = m.total_params || 0;
  const cfg = m.config || {};
  const over1 = (v) => Number.isInteger(v) && v > 1;
  let problem = null;
  if (!rows.length) problem = "none";
  // Same order as prune.normalize_plan: these models can only be copied, never pruned.
  else if (removed && over1(cfg.expert_groups)) problem = "groups";
  else if (removed && over1(cfg.experts_per_group)) problem = "chunks";
  else if (removed && cfg.legacy_experts === true) problem = "legacy";
  else if (!uniform) problem = "uniform";
  else if (K < 1) problem = "zero";
  else if (tk && K < tk) problem = "topk";
  return { rows, removed, touched: rows.filter((r) => r.removed).length, uniform, K, topK: tk, E: modelE(),
           baseB, baseP, newB: baseB - dB, newP: baseP - dP, problem, identity: removed === 0 };
}
// Most common kept count (ties: the one with fewer kept, i.e. more marks) and the layers that differ.
function mismatch(rows) {
  const cnt = new Map();
  rows.forEach((r) => cnt.set(r.kept, (cnt.get(r.kept) || 0) + 1));
  let major = null;
  for (const [k, c] of cnt) if (major === null || c > cnt.get(major) || (c === cnt.get(major) && k < major)) major = k;
  return { major, odd: rows.filter((r) => r.kept !== major) };
}
// Consecutive layers with the same removal count -> one chip.
function groupRows(rows) {
  const out = [];
  for (const r of rows) {
    const g = out[out.length - 1];
    if (g && g.removed === r.removed && g.kept === r.kept && r.index === g.last + 1) g.last = r.index;
    else out.push({ first: r.index, last: r.index, removed: r.removed, kept: r.kept });
  }
  return out;
}

function planDoc() {
  const remove = {};
  for (const [i, s] of [...S.plan].sort((a, b) => a[0] - b[0])) remove[String(i)] = [...s].sort((a, b) => a - b);
  return { format: PLAN_FORMAT, source: S.key, n_experts: modelE(), remove };
}
// Plan document -> Map(layer -> Set). Throws {key, vars} with a user-facing message. Never evaluates anything.
function parsePlanDoc(doc) {
  const fail = (key, vars) => { throw { key, vars }; };
  if (!doc || typeof doc !== "object" || Array.isArray(doc) || doc.format !== PLAN_FORMAT) fail("pl_bad_format");
  const E = modelE();
  if (doc.n_experts !== undefined && doc.n_experts !== E) fail("pl_bad_e", { a: String(doc.n_experts).slice(0, 12), b: E });
  const rem = doc.remove;
  if (!rem || typeof rem !== "object" || Array.isArray(rem)) fail("pl_bad");
  const byIdx = new Map(expertLayers().map((L) => [L.index, L]));
  const out = new Map();
  for (const [k, ids] of Object.entries(rem)) {
    if (!/^(0|[1-9][0-9]{0,5})$/.test(k)) fail("pl_bad");
    const L = byIdx.get(Number(k));
    if (!L) fail("pl_no_layer", { l: Number(k) });
    if (!Array.isArray(ids) || ids.length > 1 << 16) fail("pl_bad");
    const s = out.get(L.index) || new Set();
    for (const e of ids) {
      if (!Number.isInteger(e) || e < 0 || e >= L.n_experts) fail("pl_bad_id", { l: L.index, e: String(e).slice(0, 20) });
      s.add(e);
    }
    if (s.size) out.set(L.index, s);
  }
  return out;
}
function savePlan() {
  if (!S.key) return;
  if (S.plan.size) storeSet("localStorage", PLAN_KEY + S.key, JSON.stringify(planDoc()));
  else storeDel("localStorage", PLAN_KEY + S.key);
}
// Restores the plan saved for S.key (silently dropped if it no longer fits the model). Returns the mark count.
function restorePlan() {
  let plan = new Map();
  const raw = storeGet("localStorage", PLAN_KEY + S.key);
  if (raw) {
    try {
      const doc = JSON.parse(raw);
      if (doc && doc.source === S.key) plan = parsePlanDoc(doc);
    } catch { plan = new Map(); }
  }
  S.plan = plan;
  return countMarks();
}
// After any change of S.plan: persist, update the marks in place (keeps grid focus), redraw the panel.
function planChanged() {
  savePlan();
  if (S.layer && S.layer.n_experts) {
    const set = S.plan.get(S.layer.index), prune = S.gridMode === "prune";
    $("d-grid").querySelectorAll(".cell").forEach((c) => {
      const id = Number(c.dataset.id), rm = !!set && set.has(id);
      c.classList.toggle("rm", rm);
      c.setAttribute("aria-label", cellLabel(id, rm));
      if (prune) c.setAttribute("aria-pressed", String(rm));
    });
    paintHeat();
    renderLayerPlanNote();
  }
  drawHeat();
  document.querySelectorAll("#layer-list .lrow").forEach((r) => {
    const span = r.querySelector(".rm");
    if (span) fillRm(span, nMarks(Number(r.dataset.i)));
  });
  renderPlan();
}
function setPlanMsg(m, err) { S.planMsg = m ? Object.assign({}, m, { err: !!err }) : null; renderPlanMsg(); }
function renderPlanMsg() {
  const p = $("plan-msg"), m = S.planMsg;
  p.textContent = m ? (m.raw != null ? m.raw : t(m.key, m.vars)) : "";
  p.classList.toggle("err", !!(m && m.err));
}

function renderPlan() {
  const panel = $("plan-panel");
  if (!S.model || !expertLayers().length) { panel.hidden = true; return; }
  panel.hidden = false;
  const st = planStats();
  $("plan-count").textContent = st.removed ? t("plan_count", { n: st.removed, l: st.touched }) : t("plan_empty");
  const dB = st.baseB - st.newB, dP = st.baseP - st.newP;
  $("plan-cards").replaceChildren(
    card(t("p_removed"), num(st.removed, 0), t("p_removed_s", { l: st.touched, t: st.rows.length })),
    card(t("p_keep"), st.K != null ? String(st.K) : "–",
      st.K != null ? t("p_keep_s", { e: st.rows[0].E, k: st.topK ?? "?" }) : t("p_keep_mixed")),
    card(t("p_size"), fmtBytes(st.newB), t("p_was", { b: fmtBytes(st.baseB) }), dB ? t("p_saved", { d: fmtBytes(dB), p: pct(dB, st.baseB) }) : null),
    card(t("p_params"), fmtParams(st.newP), t("p_was", { b: fmtParams(st.baseP) }), dP ? t("p_saved", { d: fmtParams(dP), p: pct(dP, st.baseP) }) : null),
  );
  const cov = measCoverage(S.plan);
  if (cov) $("plan-cards").append(card(t("p_cov"), pct(cov.avg, 1), t("p_cov_s", { l: layerName(cov.minL), p: pct(cov.min, 1) })));
  renderPlanCheck(st);
  renderPlanLayers(st);
  renderPlanTools(st);
  renderPlanMsg();
  renderExport(st);
}
function renderPlanCheck(st) {
  const notes = [];
  if (st.problem === "uniform") {
    const { major, odd } = mismatch(st.rows);
    const list = odd.slice(0, 16).map((r) => `${layerName(r.index)}: ${minus(r.removed)}`).join(", ")
      + (odd.length > 16 ? ` … (+${odd.length - 16})` : "");
    notes.push(["warn", t("bad_uniform", { k: major, list })]);
  } else if (st.problem === "zero") notes.push(["warn", t("warn_zero")]);
  else if (STRUCTURAL.has(st.problem)) notes.push(["warn", structuralText(st.problem)]);
  else if (st.problem === "topk") notes.push(["warn", t("warn_topk", { k: st.K, t: st.topK })]);
  else if (st.removed) notes.push(["ok", t("ok_uniform", { k: st.K, e: st.rows[0].E })]);
  $("plan-check").replaceChildren(...notes.map(([c, s]) => el("p", { class: "note " + c, text: s })));
}
function renderPlanLayers(st) {
  const box = $("plan-layers");
  if (!st.removed) { box.replaceChildren(el("span", { class: "muted small", text: t("p_layers_none") })); return; }
  const major = st.uniform ? null : mismatch(st.rows).major;
  box.replaceChildren(...groupRows(st.rows).map((g) => el("button", {
    type: "button", class: "chip" + (major != null && g.kept !== major ? " bad" : ""),
    title: t("chip_title", { k: g.kept }), onclick: () => selectLayer(g.first),
    text: (g.first === g.last ? layerName(g.first) : `${layerName(g.first)}–${g.last}`) + ": " + minus(g.removed) })));
}
function renderPlanTools(st) {
  if (!S.model || $("plan-panel").hidden) return;
  st = st || planStats();
  const L = S.layer && S.layer.n_experts > 0 ? S.layer : null, cur = L ? nMarks(L.index) : 0;
  const lname = L ? layerName(L.index) : t("no_layer_sel");
  $("pt-copy").textContent = t("pt_copy", { l: lname });
  $("pt-clear-layer").textContent = t("pt_clear_layer", { l: lname });
  $("pt-range-layer").textContent = t("pt_range_layer", { l: lname });
  $("pt-copy").disabled = !cur || st.rows.length < 2;
  $("pt-clear-layer").disabled = !cur;
  $("pt-clear-all").disabled = !st.removed;
  $("pt-range-layer").disabled = !L;
  $("pt-save").disabled = !st.removed;
  $("pt-rand-n").placeholder = String(Math.max(1, Math.floor((st.E || 4) / 4)));
  renderSuggest(st);
}

// ---------- plan tools ----------
// "48-63", "1, 5, 48–63" -> Set of ids, all < n. Throws {key, vars}.
function parseIds(text, n) {
  const parts = String(text || "").replace(/\s*[-–]\s*/g, "-").split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) throw { key: "range_empty" };
  const out = new Set();
  for (const p of parts) {
    const m = p.match(/^([0-9]{1,6})(?:-([0-9]{1,6}))?$/);
    if (!m) throw { key: "range_bad", vars: { p: p.slice(0, 20) } };
    let a = Number(m[1]), b = m[2] != null ? Number(m[2]) : a;
    if (a > b) [a, b] = [b, a];
    if (b >= n) throw { key: "range_out", vars: { max: n - 1 } };
    for (let i = a; i <= b; i++) out.add(i);
  }
  return out;
}
function applyRange(all) {
  const targets = all ? expertLayers() : (S.layer && S.layer.n_experts > 0 ? [S.layer] : []);
  if (!targets.length) return;
  let ids;
  try { ids = parseIds($("pt-range").value, Math.min(...targets.map((L) => L.n_experts))); } catch (e) { setPlanMsg(e, true); return; }
  for (const L of targets) {
    const s = S.plan.get(L.index) || new Set();
    ids.forEach((i) => s.add(i));
    S.plan.set(L.index, s);
  }
  S.planMsg = { key: "msg_range", vars: { n: ids.size, l: targets.length } };
  planChanged();
}
function copyMarksToAll() {
  const L = S.layer;
  if (!L || !L.n_experts || !nMarks(L.index)) return;
  const src = [...S.plan.get(L.index)];
  if (countMarks() > src.length && !window.confirm(t("confirm_copy"))) return;
  const rows = expertLayers();
  for (const R of rows) {
    const s = new Set(src.filter((e) => e < R.n_experts));
    if (s.size) S.plan.set(R.index, s); else S.plan.delete(R.index);
  }
  S.planMsg = { key: "msg_copied", vars: { l: layerName(L.index), n: src.length, c: rows.length } };
  planChanged();
}
function clearLayerMarks() {
  const L = S.layer;
  if (!L || !nMarks(L.index)) return;
  S.plan.delete(L.index);
  S.planMsg = { key: "msg_cleared_layer", vars: { l: layerName(L.index) } };
  planChanged();
}
function clearAllMarks() {
  const n = countMarks();
  if (!n || !window.confirm(t("confirm_clear_all", { n }))) return;
  S.plan = new Map();
  S.planMsg = { key: "msg_cleared_all" };
  planChanged();
}
// Small seeded PRNG (mulberry32): the same seed gives the same marks.
function mulberry32(a) {
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let x = Math.imul(a ^ (a >>> 15), 1 | a);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}
function randomMarks() {
  const rows = expertLayers();
  if (!rows.length) return;
  const maxN = Math.min(...rows.map((L) => L.n_experts)) - 1;
  const nRaw = $("pt-rand-n").value.trim() || $("pt-rand-n").placeholder, sRaw = $("pt-seed").value.trim() || "1";
  const n = Number(nRaw), seed = Number(sRaw);
  if (!/^[0-9]+$/.test(nRaw) || n < 1 || n > maxN) { setPlanMsg({ key: "rand_bad", vars: { max: maxN } }, true); return; }
  if (!/^-?[0-9]{1,15}$/.test(sRaw) || !Number.isSafeInteger(seed)) { setPlanMsg({ key: "seed_bad" }, true); return; }
  const had = countMarks();
  if (had && !window.confirm(t("confirm_rand", { n: had }))) return;
  const plan = new Map();
  for (const L of rows) {
    // Per-layer stream: mix the layer index into the seed so layers differ.
    const rnd = mulberry32(((seed % 4294967296) ^ Math.imul(L.index + 1, 0x9E3779B1)) >>> 0);
    const a = Array.from({ length: L.n_experts }, (_, i) => i);
    for (let i = 0; i < n; i++) { const j = i + Math.floor(rnd() * (a.length - i)); [a[i], a[j]] = [a[j], a[i]]; }
    plan.set(L.index, new Set(a.slice(0, n)));
  }
  S.plan = plan;
  S.planMsg = { key: "msg_rand", vars: { n, s: seed } };
  planChanged();
}
function modelStem() {
  const P = S.presets && Array.isArray(S.presets.local) ? S.presets.local : [];
  const preset = P.find((p) => p && p.id === S.key && typeof p.label === "string");  // real-case file name
  const f = S.model && S.model.files && S.model.files[0];
  let fn = preset ? preset.label : f && typeof f.name === "string" ? f.name : String(S.key || "").split(/[\\/:]/).pop();
  fn = fn.replace(/\.gguf$/i, "").replace(/-\d{5}-of-\d{5}$/i, "");   // a split set: the set's name
  return fn.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[^A-Za-z0-9]+/, "").replace(/[.-]+$/, "") || "model";
}
function savePlanFile() {
  if (!countMarks()) return;
  const fname = modelStem().slice(0, 80) + "-plan.json";
  const url = URL.createObjectURL(new Blob([JSON.stringify(planDoc()) + "\n"], { type: "application/json" }));
  const a = el("a", { href: url, download: fname, hidden: "" });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  setPlanMsg({ key: "msg_saved", vars: { f: fname } });
}
async function loadPlanFile(file) {
  const key = S.key;
  if (!file || !S.model) return;
  if (file.size > PLAN_FILE_MAX) { setPlanMsg({ key: "pl_too_big" }, true); return; }
  let text;
  try { text = await file.text(); } catch { setPlanMsg({ key: "pl_read" }, true); return; }
  if (key !== S.key || !S.model) return;  // another model was loaded meanwhile
  let doc, plan;
  try { doc = JSON.parse(text); } catch { setPlanMsg({ key: "pl_json" }, true); return; }
  try { plan = parsePlanDoc(doc); } catch (e) { setPlanMsg(e && e.key ? e : { key: "pl_bad" }, true); return; }
  if (typeof doc.source === "string" && doc.source !== S.key
      && !window.confirm(t("pl_other_src", { s: doc.source.slice(0, 300) }))) return;
  S.plan = plan;
  S.planMsg = { key: "msg_loaded", vars: { n: countMarks() } };
  planChanged();
}

// ---------- export ----------
const RESERVED_NAMES = new Set(["CON", "PRN", "AUX", "NUL",
  ...Array.from({ length: 10 }, (_, i) => "COM" + i), ...Array.from({ length: 10 }, (_, i) => "LPT" + i)]);
// Same rules as server.export_name: returns the name without ".gguf", or null.
function exportName(raw) {
  let n = String(raw || "").trim();
  if (n.toLowerCase().endsWith(".gguf")) n = n.slice(0, -5);
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/.test(n) || n.endsWith(".")) return null;
  if (RESERVED_NAMES.has(n.split(".")[0].toUpperCase())) return null;
  return n;
}
const nParts = () => (S.model && Array.isArray(S.model.files) ? S.model.files.length : 0);
function defaultName(K, identity) {
  const suffix = identity ? (nParts() > 1 ? "-merged" : "-copy") : "-pruned-k" + K;
  return modelStem().slice(0, 80 - suffix.length).replace(/[.]+$/, "") + suffix;
}
const isLocalGguf = (m) => typeof m.source === "string" && m.source.startsWith("file:") && m.format === "gguf";
function exportBlocker(st) {
  const m = S.model;
  if (S.exp.running) return { key: "ex_running", vars: { name: S.exp.name } };
  if (S.ev.running) return { key: "ex_eval_running" };
  if (!isLocalGguf(m)) return { key: "ex_no_local" };
  if (st.problem === "uniform" || st.problem === "none") return { key: "ex_not_uniform" };
  if (st.problem === "zero") return { key: "warn_zero" };
  if (STRUCTURAL.has(st.problem)) return { text: structuralText(st.problem) };
  if (st.problem === "topk") return { key: "warn_topk", vars: { k: st.K, t: st.topK } };
  if (st.identity && !$("ex-full").checked) return { key: nParts() > 1 ? "ex_identity_merge" : "ex_identity" };
  if (!exportName($("ex-name").value)) return { key: "ex_bad_name" };
  return null;
}
function renderExport(st) {
  const full = $("ex-full");
  if (st.removed) full.checked = false;  // a full copy only makes sense with an empty plan
  full.disabled = st.removed > 0;
  $("ex-full-label").textContent = t(nParts() > 1 ? "ex_full_merge" : "ex_full");
  if (!S.nameDirty && st.K != null) $("ex-name").value = defaultName(st.K, st.identity);
  renderExportGate(st);
  renderExportStatus();
  renderExportResult();
}
function renderExportGate(st) {
  if (!S.model || $("plan-panel").hidden) return;
  const why = exportBlocker(st), name = exportName($("ex-name").value);
  $("ex-go").disabled = !!why;
  $("ex-name").setAttribute("aria-invalid", String(!name));
  const n = nParts();
  $("ex-why").textContent = why ? (why.text != null ? why.text : t(why.key, why.vars))
    : st.identity ? t(n > 1 ? "ex_ready_merge" : "ex_ready_copy", { name, n })
    : t("ex_ready", { name, k: st.K }) + (n > 1 ? t("ex_split_note", { n }) : "");
}
function renderExportStatus() {
  const x = S.exp, p = Math.round(Math.min(1, Math.max(0, x.frac || 0)) * 100);
  $("ex-status").hidden = !x.running;
  $("ex-fill").style.width = p + "%";
  $("ex-bar").setAttribute("aria-valuenow", String(p));
  $("ex-text").textContent = x.running ? `${t("ex_running", { name: x.name })} · ${p}%` + (x.msg ? " · " + x.msg : "") : "";
}
function renderExportResult() {
  const x = S.exp, err = $("ex-error"), res = $("ex-result");
  err.hidden = !x.error;
  const kids = x.error ? [t("ex_err") + ": " + x.error] : [];
  if (x.error && x.notLoaded && S.key) kids.push(" ", el("button", { type: "button", text: t("reload_model"), onclick: reloadCurrentModel }));
  err.replaceChildren(...kids);
  res.hidden = !x.result;
  if (!x.result) { res.replaceChildren(); return; }
  const r = x.result, sha = typeof r.sha256 === "string" ? r.sha256 : "";
  const row = (k, v, title, cls) => el("tr", null, el("th", { scope: "row", text: k }), el("td", { class: cls || null, text: v, title: title || null }));
  res.replaceChildren(el("b", { text: t("ex_done") + (r.identity ? " · " + t(x.parts > 1 ? "ex_merge_done" : "ex_identity_done") : "") }),
    el("table", { class: "kv" }, el("tbody", null,
      row(t("ex_path"), String(r.path || ""), null, "mono"),
      row(t("ex_size"), fmtBytes(r.size), typeof r.size === "number" ? num(r.size, 0) + " B" : null),
      row(t("ex_sha"), sha ? sha.slice(0, 16) + "…" : "–", sha || null, "mono"),
      row(t("ex_k"), r.n_experts != null ? String(r.n_experts) : "–"),
      r.lmstudio_id ? row("LM Studio", String(r.lmstudio_id), null, "mono") : null)));
}
async function startExport() {
  if (S.exp.running || !S.model) return;
  const st = planStats();
  if (exportBlocker(st)) { renderPlan(); return; }
  const name = exportName($("ex-name").value);
  const body = { key: S.key, remove: st.identity ? {} : planDoc().remove, name };
  if ($("ex-overwrite").checked) body.overwrite = true;
  const token = ++S.exp.token;
  Object.assign(S.exp, { running: true, frac: 0, msg: "", name, result: null, error: "", notLoaded: false, key: S.key, parts: nParts() });
  renderPlan();
  renderEvInputs();
  try {
    const r = await api("/api/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (token !== S.exp.token) return;
    let j;
    for (;;) {
      await sleep(500);
      if (token !== S.exp.token) return;
      j = await api("/api/job?id=" + encodeURIComponent(r.job));
      if (token !== S.exp.token) return;
      if (j.status !== "running") break;
      S.exp.frac = Number(j.progress) || 0;
      S.exp.msg = typeof j.message === "string" ? j.message : "";
      renderExportStatus();
    }
    if (j.status !== "done") throw Object.assign(new Error(j.error || j.status || "?"), { code: j.code });
    S.exp.result = j.result && typeof j.result === "object" ? j.result : {};
    refreshPresets();
    if (S.exp.key === S.key && typeof S.exp.result.path === "string") loadEvCands(S.key, S.exp.result.path);
  } catch (e) {
    if (token !== S.exp.token) return;
    S.exp.error = e.status === 409 && e.body && e.body.kind === "eval" ? t("ex_eval_running") : e.message;
    // The reload button reloads the model shown now: offer it only while that is the export's source.
    S.exp.notLoaded = S.exp.key === S.key
      && (modelNotLoaded(e) || e.code === "source_changed");
  } finally {
    if (token === S.exp.token) {
      S.exp.running = false;
      if (S.model && !$("plan-panel").hidden) renderPlan(); else { renderExportStatus(); renderExportResult(); }
      if (S.model) renderEvInputs();
    }
  }
}

// ---------- routing measurement (milestone 3) ----------
// Mirrors moeatlas.routing: scores(), ranking() and suggest_remove() must give the same order.
const METRICS = ["reap", "freq", "weight", "act"];
const MEAS_MAX_CHARS = 4000000;          // server limit for all texts together (the server reports its own)
const MEAS_MAX_TEXTS = 2000;             // server limit for the number of texts
const MEAS_FILE_MAX = 8 << 20;           // largest text file accepted
// Sequential one-hue ramp (blue 100..700). Dark mode runs it the other way, so "near zero"
// recedes toward the surface in both themes and "most used" stands out.
const HEAT_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
                   "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"];
const darkQuery = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
function heatColor(x) {
  const ramp = darkQuery && darkQuery.matches ? HEAT_RAMP.slice().reverse() : HEAT_RAMP;
  const i = Math.round(Math.max(0, Math.min(1, Number(x) || 0)) * (ramp.length - 1));
  return ramp[i];
}
function heatGradient() {
  const n = 7;
  return `linear-gradient(90deg, ${Array.from({ length: n }, (_, i) => heatColor(i / (n - 1))).join(", ")})`;
}

function measResult() {
  const d = S.meas.data;
  return d && d.key === S.key && d.result && d.result.layers && typeof d.result.layers === "object" ? d.result : null;
}
function measLayer(i) {
  const r = measResult(), Lm = r ? r.layers[String(i)] : null;
  return Lm && Array.isArray(Lm.count) ? Lm : null;
}
// The measured row of a layer, if it fits the layer's expert count.
function measFit(L) { const Lm = measLayer(L.index); return Lm && Lm.count.length === L.n_experts ? Lm : null; }
// Expert layers the engine runs in normal decoding. MTP / NextN blocks (GLM, DeepSeek) only run for
// speculative decoding, so a measurement never has them.
function runLayers() { return expertLayers().filter((L) => L.kind !== "mtp"); }
// The measurement covers every expert layer the engine runs, with the right expert count.
function measOK() {
  const rows = runLayers();
  return !!measResult() && rows.length > 0 && rows.every((L) => measFit(L));
}
// Expert layers without a measurement while measOK() holds (MTP layers).
function unmeasured() { return expertLayers().filter((L) => !measFit(L)); }
function measHasReap() { const r = measResult(); return !!(r && r.reap); }
// Every measured expert layer has this per-expert array (an imatrix has no "weight"; "act" only on request).
function measHas(field) {
  const rows = expertLayers().map(measFit).filter(Boolean);
  return rows.length > 0 && rows.every((Lm) => Array.isArray(Lm[field]) && Lm[field].length === Lm.count.length);
}
function metricOK(m) {
  if (m === "reap") return measHasReap();
  if (m === "weight" || m === "act") return measHas(m);
  return m === "freq";
}
function measMetric() {
  if (metricOK(S.meas.metric)) return S.meas.metric;
  return measHasReap() ? "reap" : "freq";
}
function measIsImatrix() { const d = S.meas.data; return !!(d && d.key === S.key && d.source === "imatrix"); }
function measScores(Lm, metric) {
  const zero = () => Lm.count.map(() => 0);
  if (metric === "freq") return Lm.count.map(Number);
  if (metric === "weight") return Array.isArray(Lm.weight) ? Lm.weight.map(Number) : zero();
  if (metric === "act") return Array.isArray(Lm.act) ? Lm.act.map((a, e) => (Lm.count[e] ? a / Lm.count[e] : 0)) : zero();
  return Lm.reap ? Lm.reap.map((r, e) => (Lm.count[e] ? r / Lm.count[e] : 0)) : zero();
}
function measRanking(Lm, metric) {
  const s = measScores(Lm, metric), p = Lm.prob || [];
  return s.map((_, e) => e).sort((a, b) => (s[b] - s[a]) || ((p[b] || 0) - (p[a] || 0)) || (a - b));
}
// Keep the K best experts of every layer. A GGUF has one expert count for all layers, so a layer
// without a measurement (MTP) keeps the same number: its lowest-numbered experts.
function suggestPlan(K, metric) {
  const plan = new Map();
  for (const L of expertLayers()) {
    const Lm = measFit(L);
    const order = Lm ? measRanking(Lm, metric) : Array.from({ length: L.n_experts }, (_, e) => e);
    const rm = order.slice(K);
    if (rm.length) plan.set(L.index, new Set(rm));
  }
  return plan;
}
// Share of the measured routing decisions that land on experts the plan keeps (per measured layer).
function measCoverage(plan) {
  if (!measOK()) return null;
  let sum = 0, n = 0, min = Infinity, minL = null;
  for (const L of expertLayers()) {
    const Lm = measFit(L), tot = Lm ? Lm.count.reduce((a, b) => a + b, 0) : 0;
    if (!tot) continue;
    let kept = tot;
    const rm = plan.get(L.index);
    if (rm) for (const e of rm) kept -= Lm.count[e] || 0;
    const c = kept / tot;
    sum += c; n++;
    if (c < min) { min = c; minL = L.index; }
  }
  return n ? { avg: sum / n, min, minL } : null;
}

// ---------- measurement texts ----------
function splitPasted(text) {
  return String(text || "").split(/^[ \t]*-{3,}[ \t]*$/m).map((s) => s.trim()).filter(Boolean);
}
// One text from a JSON record: plain string, {text}, {content}, chat {messages} / ShareGPT
// {conversations}, or {prompt, completion|response}.
function jsonText(o) {
  if (typeof o === "string") return o;
  if (!o || typeof o !== "object") return "";
  if (typeof o.text === "string") return o.text;
  if (typeof o.content === "string") return o.content;
  const msgs = Array.isArray(o.messages) ? o.messages : Array.isArray(o.conversations) ? o.conversations : null;
  if (msgs) {
    return msgs.map((m) => {
      if (!m || typeof m !== "object") return "";
      const c = m.content != null ? m.content : m.value;
      if (typeof c === "string") return c;
      if (Array.isArray(c)) return c.map((p) => (p && typeof p.text === "string" ? p.text : "")).filter(Boolean).join("\n");
      return "";
    }).filter(Boolean).join("\n\n");
  }
  if (typeof o.prompt === "string") {
    const ans = typeof o.completion === "string" ? o.completion : typeof o.response === "string" ? o.response : "";
    return ans ? o.prompt + "\n" + ans : o.prompt;
  }
  return "";
}
// {texts, error?: string key, skipped?: number of unusable .jsonl lines}
function fileTexts(name, text) {
  const lower = name.toLowerCase();
  if (lower.endsWith(".jsonl")) {
    const texts = [];
    let bad = 0, unknown = 0;
    for (const line of text.split(/\r?\n/)) {
      if (!line.trim()) continue;
      let v;
      try { v = JSON.parse(line); } catch { bad++; continue; }
      const s = jsonText(v);
      if (s.trim()) texts.push(s); else unknown++;
    }
    if (texts.length) return { texts, skipped: bad + unknown };
    return { texts, error: unknown ? "meas_file_shape" : bad ? "meas_file_json" : "meas_file_empty" };
  }
  if (lower.endsWith(".json")) {
    let v;
    try { v = JSON.parse(text); } catch { return { texts: [], error: "meas_file_json" }; }
    const all = (Array.isArray(v) ? v : [v]).map(jsonText), texts = all.filter((s) => s.trim());
    return texts.length ? { texts, skipped: all.length - texts.length } : { texts, error: "meas_file_shape" };
  }
  return text.trim() ? { texts: [text] } : { texts: [], error: "meas_file_empty" };
}
// File bytes as text: UTF-8 (with or without BOM), UTF-16 with BOM, else Windows-1250 (legacy).
async function decodeFile(f) {
  const b = new Uint8Array(await f.arrayBuffer());
  if (b[0] === 0xFF && b[1] === 0xFE) return { text: new TextDecoder("utf-16le").decode(b.subarray(2)) };
  if (b[0] === 0xFE && b[1] === 0xFF) return { text: new TextDecoder("utf-16be").decode(b.subarray(2)) };
  try { return { text: new TextDecoder("utf-8", { fatal: true }).decode(b) }; }
  catch { return { text: new TextDecoder("windows-1250").decode(b), legacy: true }; }
}
function measTexts() { return [...splitPasted($("meas-text").value), ...S.meas.files.flatMap((f) => f.texts)]; }
function measTextStats() {
  const texts = measTexts();
  return { n: texts.length, chars: texts.reduce((a, s) => a + s.length, 0) };
}
async function addMeasFiles(list) {
  const errs = [];
  for (const f of list) {
    if (f.size > MEAS_FILE_MAX) { errs.push(t("meas_file_big", { f: f.name })); continue; }
    let dec;
    try { dec = await decodeFile(f); } catch { errs.push(t("meas_file_err", { f: f.name })); continue; }
    const { texts, error, skipped } = fileTexts(f.name, dec.text);
    if (error) { errs.push(t(error, { f: f.name })); continue; }
    if (dec.legacy) errs.push(t("meas_file_enc", { f: f.name }));
    if (skipped) errs.push(t("meas_file_skip", { f: f.name, n: num(skipped, 0) }));
    S.meas.files.push({ name: f.name, texts, chars: texts.reduce((a, s) => a + s.length, 0) });
  }
  S.meas.fileMsg = errs.join(" · ");
  renderMeasInputs();
}
function removeMeasFile(i) {
  S.meas.files.splice(i, 1);
  S.meas.fileMsg = "";
  renderMeasInputs();
  $("meas-files-btn").focus();
}

// ---------- measurement panel ----------
function measBlocker(st) {
  const m = S.model;
  if (!isLocalGguf(m)) return t("meas_no_local");
  if ((m.files || []).length > 1) return t("meas_multi");
  if (S.engine == null) return t("meas_engine_wait");
  if (!S.engine.ok) return engineError(S.engine);
  if (S.ev.running) return t("meas_eval_running");
  if (S.imx.running && S.imx.key === S.key) return t("meas_imx_running");
  if (!st.n) return t("meas_no_text");
  const maxT = Number(S.engine.max_texts) || MEAS_MAX_TEXTS, maxC = Number(S.engine.max_chars) || MEAS_MAX_CHARS;
  if (st.n > maxT) return t("meas_too_many", { n: num(maxT, 0), m: num(st.n, 0) });
  if (st.chars > maxC) return t("meas_too_much");
  return null;
}
// Use the engine's structured error code when available.
function engineError(e) {
  const k = "eng_" + e.code;
  if (typeof e.code === "string" && TEXT[k]) {
    const info = e.info && typeof e.info === "object" ? e.info : {};
    return t(k, { dir: String(info.dir || ""), names: String(info.names || "") });
  }
  return e.error || t("meas_engine_err");
}
function renderMeas() {
  const panel = $("meas-panel");
  if (!S.model || !expertLayers().length) { panel.hidden = true; return; }
  panel.hidden = false;
  const eng = S.engine;
  $("meas-engine").textContent = eng && eng.ok ? t("meas_engine_ok", { l: eng.label }) : "";
  renderMeasInputs();
  renderMeasStatus();
  renderImx();
  renderMeasResult();
}
function renderMeasInputs() {
  if (!S.model) return;
  const st = measTextStats(), why = measBlocker(st), running = S.meas.running;
  $("meas-count").textContent = tn("meas_count", st.n, { c: num(st.chars, 0), t: num(Math.round(st.chars / 4), 0) });
  $("meas-filelist").replaceChildren(...S.meas.files.map((f, i) => el("span", { class: "chip file-chip" },
    tn("meas_file_chip", f.texts.length, { f: f.name }),
    el("button", { type: "button", class: "chip-x", "aria-label": t("meas_file_rm", { f: f.name }), title: t("meas_file_rm", { f: f.name }),
      text: "×", disabled: running ? "" : null, onclick: () => removeMeasFile(i) }))));
  $("meas-file-msg").textContent = S.meas.fileMsg || "";
  $("meas-go").disabled = running || !!why;
  $("meas-text").disabled = running;
  $("meas-files-btn").disabled = running;
  $("meas-reap").disabled = running;
  const other = running && S.meas.runKey !== S.key, name = S.meas.runName || "?";
  let note = "";
  if (S.meas.notice === "busy") note = running ? t("meas_busy", { name }) : t("meas_busy_done");
  else if (running && S.meas.notice === "attached") note = t("meas_attached", { name });
  else if (other) note = t("meas_other", { name });
  $("meas-notice").hidden = !note;
  $("meas-notice").textContent = note;
  $("meas-why").textContent = running ? "" : why || t("meas_ready");
}
// Format the worker's token counts and rate for display.
function measMsg(raw) {
  const m = /^Measuring: (\d+) \/ (\d+) tokens(?: \(([\d.]+) tokens\/s\))?$/.exec(raw || "");
  if (m) return t("meas_prog", { d: num(Number(m[1]), 0), n: num(Number(m[2]), 0) }) + (m[3] ? t("meas_prog_rate", { r: num(Number(m[3]), 1) }) : "");
  if (raw === "Loading model") return t("meas_loading");
  if (!raw || raw === "Starting") return t("job_start");
  return raw;
}
function renderMeasStatus() {
  const running = S.meas.running;
  $("meas-status").hidden = !running;
  $("meas-cancel").hidden = !running;
  $("meas-cancel").disabled = !running || !S.meas.job || S.meas.cancelling;
  if (running) {
    const p = Math.round(100 * (S.meas.frac || 0));
    $("meas-fill").style.width = p + "%";
    $("meas-bar").setAttribute("aria-valuenow", String(p));
    $("meas-msg").textContent = measMsg(S.meas.msg) + ` · ${p}%`;
  }
  const err = $("meas-error");
  const cancelled = S.meas.error === "cancelled";
  err.hidden = !S.meas.error;
  err.classList.toggle("error", !cancelled);
  err.classList.toggle("muted", cancelled);
  err.setAttribute("role", cancelled ? "status" : "alert");
  const label = S.meas.errorKey && S.meas.errorKey !== S.key ? t("meas_err_of", { name: S.meas.errorName || "?" }) : t("meas_err");
  err.textContent = cancelled ? (S.meas.errorKey && S.meas.errorKey !== S.key ? label + ": " : "") + t("meas_cancelled")
    : S.meas.error ? label + ": " + S.meas.error : "";
}
function renderMeasResult() {
  const box = $("meas-result"), r = measResult();
  if (!r) {
    box.hidden = true;
    $("meas-none").hidden = S.meas.running;
    $("meas-none").textContent = S.meas.gone ? t("meas_gone") : S.meas.data && S.meas.data.key === S.key ? t("meas_mismatch") : t("meas_none");
    return;
  }
  $("meas-none").hidden = true;
  if (!measOK()) { box.hidden = true; $("meas-none").hidden = false; $("meas-none").textContent = t("meas_mismatch"); return; }
  box.hidden = false;
  const d = S.meas.data, secs = Number(r.run_seconds) || 0, imx = measIsImatrix();
  if (imx) {
    const info = d.imatrix && typeof d.imatrix === "object" ? d.imatrix : {};
    const ds = Array.isArray(info.datasets) ? info.datasets.filter((s) => typeof s === "string").join(", ") : "";
    $("meas-summary").textContent = t("imx_summary", { dataset: ds || t("imx_unknown"),
      tok: r.tokens != null ? num(Number(r.tokens) || 0, 0) : "?", file: info.file || "?" });
  } else {
    $("meas-summary").textContent = t("meas_summary", { d: d.created || "?", n: num(d.n_texts || r.texts || 0, 0),
      tok: num(r.tokens || 0, 0), s: num(Number(r.seconds) || 0, 0), r: secs ? num((r.tokens || 0) / secs, 1) : "–" });
  }
  // Average selections per expert in the layer with the fewest selections (sum of counts = tokens x
  // top_k): below ~20 the ranking is mostly noise.
  const sel = runLayers().map((L) => measFit(L).count.reduce((a, b) => a + (Number(b) || 0), 0));
  const perExpert = Math.min(...sel) / (modelE() || 1);
  $("meas-warn").hidden = perExpert >= 20;
  $("meas-warn").textContent = perExpert < 20 ? t("meas_few", { a: num(perExpert, 1) }) : "";
  const notes = imx ? [t("imx_note")] : [], short = Array.isArray(r.short_layers) ? r.short_layers.filter(Number.isInteger) : [];
  if (short.length) notes.push(t("meas_short", { l: short.map(layerName).join(", ") }));
  const unm = unmeasured();
  if (unm.length) notes.push(t("meas_mtp", { l: unm.map((L) => layerName(L.index)).join(", ") }));
  $("meas-note").hidden = !notes.length;
  $("meas-note").textContent = notes.join(" ");
  const metric = measMetric();
  for (const m of METRICS) {
    const b = $("mm-" + m);
    b.classList.toggle("on", m === metric);
    b.setAttribute("aria-pressed", String(m === metric));
    b.disabled = !metricOK(m);
    b.title = b.disabled ? t("m_none") : "";
  }
  $("meas-metric-note").textContent = t("m_note_" + metric);
  $("meas-legend").replaceChildren(
    el("span", null, t("heat_lo"), " ", el("i", { class: "heat-ramp", style: { background: heatGradient() } }), " ", t("heat_hi"),
      " · ", t("heat_scale", { m: t("m_" + metric) })),
    el("span", null, el("i", { style: { background: "var(--danger)" } }), t("heat_rm")));
  drawHeat();
}
function setMeasMetric(m) {
  if (!METRICS.includes(m)) return;
  S.meas.metric = m;
  renderMeasResult();
  if (S.layer) paintHeat();
  if (S.model && !$("plan-panel").hidden) renderPlanTools();
}

// Whole-model heatmap: one row per expert layer, one column per expert.
function drawHeat() {
  const cv = $("meas-canvas"), wrap = cv.parentElement;
  if (!measOK() || $("meas-result").hidden) { S.meas.geo = null; return; }
  const rows = expertLayers().filter((L) => measFit(L));
  const E = Math.max(...rows.map((L) => L.n_experts));
  const padL = 40, padT = 16;
  const cw = Math.max(2, Math.min(14, Math.floor((Math.max(240, wrap.clientWidth) - padL - 4) / E)));
  const ch = Math.max(3, Math.min(14, Math.floor(440 / rows.length)));
  const W = padL + cw * E, H = padT + ch * rows.length, dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  cv.style.width = W + "px"; cv.style.height = H + "px";
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const css = getComputedStyle(document.documentElement);
  const muted = css.getPropertyValue("--muted").trim(), text = css.getPropertyValue("--text").trim();
  const danger = css.getPropertyValue("--danger").trim();
  const metric = measMetric(), gapX = cw >= 6 ? 1 : 0, gapY = ch >= 6 ? 1 : 0;
  g.font = "10px 'Segoe UI', system-ui, sans-serif";
  g.textBaseline = "middle";
  const rowStep = Math.ceil(12 / ch);
  rows.forEach((L, ri) => {
    const Lm = measLayer(L.index), s = measScores(Lm, metric), mx = Math.max(...s) || 1, rm = S.plan.get(L.index);
    const y = padT + ri * ch;
    for (let e = 0; e < s.length; e++) {
      g.fillStyle = rm && rm.has(e) ? danger : heatColor(s[e] / mx);
      g.fillRect(padL + e * cw, y, cw - gapX, ch - gapY);
    }
    if (ri % rowStep === 0) { g.fillStyle = muted; g.textAlign = "left"; g.fillText("#" + L.index, 2, y + ch / 2); }
  });
  const colStep = [1, 2, 4, 8, 16, 32, 64].find((k) => k * cw >= 22) || 64;
  g.fillStyle = muted; g.textAlign = "center";
  for (let e = 0; e < E; e += colStep) g.fillText(String(e), padL + e * cw + cw / 2, padT / 2);
  const si = rows.findIndex((L) => L.index === S.sel);
  if (si >= 0) {
    g.strokeStyle = text; g.lineWidth = 1.5;
    g.strokeRect(padL - 1.5, padT + si * ch - 1, cw * E + 2, ch + 1);
  }
  S.meas.geo = { padL, padT, cw, ch, E, rows: rows.map((L) => L.index) };
}
function heatHit(ev) {
  const G = S.meas.geo;
  if (!G) return null;
  const r = $("meas-canvas").getBoundingClientRect();
  const e = Math.floor((ev.clientX - r.left - G.padL) / G.cw), ri = Math.floor((ev.clientY - r.top - G.padT) / G.ch);
  if (e < 0 || e >= G.E || ri < 0 || ri >= G.rows.length) return null;
  return { layer: G.rows[ri], e };
}

// Lines about one expert's measured usage (tooltips).
function usageLines(i, e) {
  const Lm = measLayer(i);
  if (!Lm || e >= Lm.count.length) return [];
  const n = Lm.count[e], metric = measMetric(), r = measResult() || {};
  const out = [n ? t("u_count", { n: num(n, 0), p: pct(n, Lm.tokens || r.tokens || 0) }) : t("u_none")];
  if (n && Array.isArray(Lm.weight)) out.push(t("u_weight", { w: num(Lm.weight[e] / n, 3) }));
  if (n && Lm.reap) out.push(t("u_reap", { r: num(Lm.reap[e] / n, 3) }));
  if (n && Array.isArray(Lm.act)) out.push(t("u_act", { a: sig(Lm.act[e] / n) }));
  out.push(t("u_rank", { m: t("m_" + metric), r: measRanking(Lm, metric).indexOf(e) + 1, e: Lm.count.length }));
  return out;
}
// Heat colours on the layer's expert grid; cells marked for removal keep their stripes.
function paintHeat() {
  const L = S.layer, g = $("d-grid"), leg = $("d-heat");
  if (!L || !L.n_experts) { leg.hidden = true; return; }
  const Lm = measLayer(L.index), ok = !!Lm && Lm.count.length === L.n_experts;
  const metric = measMetric(), s = ok ? measScores(Lm, metric) : null, mx = s ? Math.max(...s) || 1 : 1;
  g.classList.toggle("heat", ok);
  g.querySelectorAll(".cell").forEach((c) => {
    c.style.background = ok && !c.classList.contains("rm") ? heatColor(s[Number(c.dataset.id)] / mx) : "";
  });
  const mtp = !ok && L.kind === "mtp" && measOK();
  leg.hidden = !ok && !mtp;
  if (ok) {
    leg.replaceChildren(el("span", null, t("heat_lo"), " ", el("i", { class: "heat-ramp", style: { background: heatGradient() } }), " ",
      t("heat_hi"), " · ", t("heat_scale", { m: t("m_" + metric) })));
  } else if (mtp) leg.replaceChildren(el("span", null, t("heat_mtp")));
}

async function loadMeasure(key) {
  const token = ++S.meas.loadToken;
  let data = null, gone = false;
  try {
    data = await api("/api/measure?key=" + encodeURIComponent(key));
  } catch (e) { gone = !!(e.body && e.body.code === "not_loaded"); /* else: no measurement yet */ }
  if (token !== S.meas.loadToken || key !== S.key) return;
  S.meas.data = data && typeof data === "object" ? data : null;
  S.meas.gone = gone;
  renderMeas();
  if (S.layer) paintHeat();
  if (!$("plan-panel").hidden) renderPlan();
}
function measName(key) { return String(key || "").split(/[\\/:]/).pop() || "?"; }
function measFocus(id) { const b = $(id); if (b && !b.disabled && !b.hidden) b.focus({ preventScroll: true }); }
async function startMeasure() {
  if (S.meas.running || !S.model) return;
  if (measBlocker(measTextStats())) { renderMeasInputs(); return; }   // shows why
  const texts = measTexts(), token = ++S.meas.token;
  Object.assign(S.meas, { running: true, frac: 0, msg: "", error: "", notice: "", job: null, cancelling: false,
    runKey: S.key, runName: modelStem(), ownFocus: document.activeElement === $("meas-go") });
  renderMeas();
  let job;
  try {
    const body = { key: S.key, texts, reap: $("meas-reap").checked };
    job = (await api("/api/measure", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).job;
  } catch (e) {
    if (token !== S.meas.token) return;
    if (e.status === 409 && e.body && (e.body.kind === "eval" || e.body.kind === "imatrix")) {
      // a verification (or an imatrix of this model) runs: the measurement waits for it
      Object.assign(S.meas, { running: false, error: t(e.body.kind === "eval" ? "meas_eval_running" : "meas_imx_running"),
        errorKey: S.key, errorName: modelStem() });
      if (S.model) renderMeas();
      measFocus("meas-go");
      return;
    }
    if (e.status === 409 && e.body && typeof e.body.job === "string") {
      // Another measurement runs (another tab, or started before a reload). Show it, and say
      // plainly that these texts were not measured.
      job = e.body.job;
      const k = typeof e.body.key === "string" ? e.body.key : null;
      // focus stays put: the Cancel button now belongs to someone else's run
      Object.assign(S.meas, { notice: "busy", runKey: k, runName: k === S.key ? modelStem() : measName(k), ownFocus: false });
    } else {
      const gone = e.status === 404 && e.body && e.body.code === "not_loaded";
      Object.assign(S.meas, { running: false, error: gone ? t("meas_gone") : e.message, errorKey: S.key, errorName: modelStem() });
      if (S.model) renderMeas();
      measFocus("meas-go");
      return;
    }
  }
  if (token !== S.meas.token) return;
  await followMeasure(job, token);
}
// Follow a measurement started elsewhere (reported by /api/engine after a page reload).
async function attachMeasure(running) {
  if (S.meas.running || !running || typeof running.job !== "string") return;
  const token = ++S.meas.token, k = typeof running.key === "string" ? running.key : null;
  Object.assign(S.meas, { running: true, frac: 0, msg: "", error: "", notice: "attached", job: null, cancelling: false,
    runKey: k, runName: k === S.key ? modelStem() : measName(k), ownFocus: false });
  await followMeasure(running.job, token);
}
async function followMeasure(job, token) {
  try {
    S.meas.job = job;
    if (S.model) { renderMeas(); renderEvInputs(); }
    if (S.meas.ownFocus) measFocus("meas-cancel");  // the start button just disabled itself
    let j;
    for (;;) {
      await sleep(1000);
      if (token !== S.meas.token) return;
      j = await api("/api/job?id=" + encodeURIComponent(job));
      if (token !== S.meas.token) return;
      if (j.status !== "running") break;
      S.meas.frac = Number(j.progress) || 0;
      S.meas.msg = typeof j.message === "string" ? j.message : "";
      if (S.model) renderMeasStatus();
    }
    if (j.status !== "done") throw Object.assign(new Error(j.error || j.status || "?"), { code: j.code });
    if (S.meas.runKey === S.key) await loadMeasure(S.key);
  } catch (e) {
    if (token !== S.meas.token) return;
    S.meas.error = e.code === "cancelled" ? "cancelled" : e.message;   // "cancelled" is shown as a plain notice
    S.meas.errorKey = S.meas.runKey;
    S.meas.errorName = S.meas.runName;
  } finally {
    if (token === S.meas.token) {
      const a = document.activeElement;
      const refocus = a === $("meas-cancel") || (S.meas.ownFocus && (!a || a === document.body));
      Object.assign(S.meas, { running: false, job: null, cancelling: false, ownFocus: false });
      if (S.model) { renderMeas(); renderEvInputs(); if (refocus) measFocus($("meas-go").disabled ? "meas-text" : "meas-go"); }
    }
  }
}
async function refreshEngine() {
  let j = null;
  try { j = await api("/api/engine"); } catch { /* engine unknown */ }
  S.engine = j && typeof j === "object" ? j : { ok: false };
  if (S.model) renderMeas();
  if (S.model) renderEval();
  if (S.engine.running) attachMeasure(S.engine.running);
  if (S.engine.running_eval) attachEval(S.engine.running_eval);
  const ri = Array.isArray(S.engine.running_imatrix) ? S.engine.running_imatrix.filter((x) => x && typeof x.job === "string") : [];
  if (ri.length) attachImx(ri.find((x) => x.key === S.key) || ri[0]);
}
async function cancelMeasure() {
  if (!S.meas.running || !S.meas.job || S.meas.cancelling) return;
  if (S.meas.notice && !window.confirm(t("confirm_cancel_other", { name: S.meas.runName || "?" }))) return;
  S.meas.cancelling = true;
  if (document.activeElement === $("meas-cancel")) S.meas.ownFocus = true;  // give focus back when it ends
  renderMeasStatus();
  try {
    await api("/api/measure/cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job: S.meas.job }) });
  } catch { S.meas.cancelling = false; renderMeasStatus(); }
}
function csvCell(v) { return v == null ? "" : String(v); }
function saveMeasCsv() {
  const r = measResult();
  if (!r) return;
  const lines = ["layer,expert,count,weight_sum,reap_sum,reap_mean,prob_sum,act_sum,act_mean"];
  const mean = (v, n) => (v != null && n ? v / n : v != null ? 0 : null);
  for (const L of expertLayers()) {
    const Lm = measLayer(L.index);
    if (!Lm) continue;
    for (let e = 0; e < Lm.count.length; e++) {
      const n = Lm.count[e], reap = Lm.reap ? Lm.reap[e] : null, act = Array.isArray(Lm.act) ? Lm.act[e] : null;
      lines.push([L.index, e, n, Array.isArray(Lm.weight) ? Lm.weight[e] : null, reap, mean(reap, n),
        Lm.prob ? Lm.prob[e] : null, act, mean(act, n)].map(csvCell).join(","));
    }
  }
  const fname = modelStem().slice(0, 80) + "-routing.csv";
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  const a = el("a", { href: url, download: fname, hidden: "" });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ---------- measured suggestion (plan tools) ----------
function suggRange() { const E = modelE(); return { a: Math.max(1, topK() || 1), b: E }; }
function suggDefaultK(st) {
  const { a, b } = suggRange();
  if (st && st.K != null && st.removed && st.K >= a && st.K <= b) return st.K;
  return Math.max(a, Math.floor(b / 2));
}
function suggK(st) {
  const raw = $("pt-sugg-k").value.trim() || String(suggDefaultK(st));
  const { a, b } = suggRange();
  if (!/^[0-9]{1,6}$/.test(raw)) return null;
  const K = Number(raw);
  return K >= a && K <= b ? K : null;
}
function renderSuggest(st) {
  const ok = measOK(), metric = measMetric();
  for (const id of ["pt-sugg", "pt-sugg-k", "pt-sugg-metric"]) $(id).disabled = !ok;
  $("pt-sugg-metric").value = metric;
  for (const m of METRICS) $("pt-sugg-metric").querySelector(`option[value="${m}"]`).disabled = !metricOK(m);
  $("pt-sugg-k").placeholder = String(suggDefaultK(st));
  const out = $("pt-sugg-cov");
  if (!ok) { out.textContent = t("sugg_need"); return; }
  const K = suggK(st);
  if (K == null) { const { a, b } = suggRange(); out.textContent = t("sugg_bad", { a, b }); return; }
  const cov = measCoverage(suggestPlan(K, metric)), unm = unmeasured();
  out.textContent = (cov ? t("sugg_cov", { p: pct(cov.avg, 1), q: `${layerName(cov.minL)} ${pct(cov.min, 1)}` }) : "") +
    (unm.length ? t("sugg_mtp", { l: unm.map((L) => layerName(L.index)).join(", ") }) : "");
}
function applySuggestion() {
  if (!measOK()) return;
  const K = suggK(planStats());
  if (K == null) { const { a, b } = suggRange(); setPlanMsg({ key: "sugg_bad", vars: { a, b } }, true); return; }
  const had = countMarks();
  if (had && !window.confirm(t("confirm_sugg", { n: had }))) return;
  const metric = measMetric(), plan = suggestPlan(K, metric), cov = measCoverage(plan);
  S.plan = plan;
  S.planMsg = { key: "msg_sugg", vars: { k: K, m: t("m_" + metric), p: cov ? pct(cov.avg, 1) : "–" } };
  planChanged();
}

// ---------- events ----------
// ---------- verification (milestone 4) ----------
// The same texts and prompts run on the original and on pruned versions of it (server:
// moeatlas/evaluate.py); the table compares quality (perplexity, agreement, KL, answers) and speed.
const EV_MAX_CANDS = 4, EV_MAX_TEXTS = 500, EV_MAX_CHARS = 400000, EV_MAX_PROMPTS = 50, EV_MAX_EXPECT = 8;
const EV_TOKENS = { min: 16, max: 1024, def: 200 };
const EV_CONTROL_CHARS = 10000;   // approximate length of the built-in control texts
const EV_FEW_PROMPTS = 10;        // below this a pass count cannot separate models
const EV_LONG_S = 30 * 60;        // estimates above this get a warning
const EV_SAMPLES = "What is 17 * 23? Write only the number.\n=> 391\n---\nWrite a Python function named reverse that reverses a string.\n=> def reverse\n---\nWhat is the capital of Hungary? Answer in one sentence.\n=> Budapest\n---\nWhat is the chemical formula of water? Write only the formula.\n=> H2O\n---\nList the days of the week in English, separated by commas.\n=> Monday\n=> Sunday";

function evTexts() { return [...splitPasted($("ev-text").value), ...S.ev.files.flatMap((f) => f.texts)]; }
function evTextStats() {
  const texts = evTexts();
  return { n: texts.length, chars: texts.reduce((a, s) => a + s.length, 0) };
}
// Prompt box: prompts separated by a line of ---; a line starting with => is an expected word or phrase.
function evPrompts() {
  return splitPasted($("ev-prompts").value).map((block) => {
    const body = [], expect = [];
    for (const line of block.split(/\r?\n/)) {
      const m = /^\s*=>\s?(.*)$/.exec(line);
      if (m) { if (m[1].trim()) expect.push(m[1].trim()); } else body.push(line);
    }
    return { prompt: body.join("\n").trim(), expect };
  }).filter((p) => p.prompt);
}
function evMaxTokens() {
  const v = $("ev-max").value.trim();
  if (!/^\d{1,5}$/.test(v)) return null;
  const n = Number(v);
  return n >= EV_TOKENS.min && n <= EV_TOKENS.max ? n : null;
}
function fmtDur(s) {
  if (!Number.isFinite(s) || s < 0) return "–";
  if (s < 90) return t("dur_s", { n: num(Math.max(1, Math.round(s)), 0) });
  if (s < 90 * 60) return t("dur_m", { n: num(Math.round(s / 60), 0) });
  return t("dur_h", { n: num(s / 3600, 1) });
}
function fmtDelta(v) {
  if (v == null || !Number.isFinite(v)) return "–";
  const a = Math.abs(v), d = a < 10 ? 1 : 0;
  if (Number(a.toFixed(d)) === 0) return "±0%";
  return (v > 0 ? "+" : "−") + num(a, d) + "%";
}
function fmtDate(sec) {
  if (!Number.isFinite(sec)) return "";
  try { return new Date(sec * 1000).toLocaleString(loc(), { dateStyle: "short", timeStyle: "short" }); } catch { return ""; }
}
// Typical run time before the start (the server skips models it has measured before; a pruned
// model that talks up to the length limit takes longer). Speed: a warm-up and 3 probes on a fixed
// 2000-character prompt (the task texts repeated when they are short), as in evaluate.est_serve.
function evEstimate(st, prompts) {
  const chars = st.chars + ($("ev-control").checked ? EV_CONTROL_CHARS : 0);
  const maxTok = evMaxTokens() || EV_TOKENS.def;
  const perModel = 30 + chars / 3.5 / 26 + 20 + 4 * ((st.chars ? 2000 : 0) / 3.5 / 26 + 32 / 12)
    + prompts.length * (Math.min(maxTok, 150) / 12 + 2);
  return perModel * (1 + S.ev.sel.size);
}
function evBusyText(kind) {
  return kind === "measure" ? t("ev_meas_running") : kind === "export" ? t("ev_export_running") : t("ev_other_running");
}
function evBlocker(st, prompts) {
  const m = S.model;
  if (!isLocalGguf(m)) return t("ev_no_local");
  if ((m.files || []).length > 1) return t("ev_multi");
  if (S.engine == null) return t("meas_engine_wait");
  if (!S.engine.ok) return engineError(S.engine);
  if (S.meas.running) return t("ev_meas_running");
  if (S.exp.running) return t("ev_export_running");
  if (S.ev.cands == null) return S.ev.candErr || t("ev_cands_wait");
  if (!S.ev.sel.size) return t("ev_pick");
  if (S.ev.sel.size > EV_MAX_CANDS) return t("ev_too_many_cands", { n: EV_MAX_CANDS });
  if (!st.n) return t("ev_no_text");
  if (st.n > EV_MAX_TEXTS) return t("ev_too_many_texts", { n: num(EV_MAX_TEXTS, 0) });
  if (st.chars > EV_MAX_CHARS) return t("ev_too_much");
  if (prompts.length > EV_MAX_PROMPTS) return t("ev_too_many_prompts", { n: EV_MAX_PROMPTS });
  if (prompts.some((p) => p.expect.length > EV_MAX_EXPECT)) return t("ev_too_many_expect", { n: EV_MAX_EXPECT });
  if (evMaxTokens() == null) return t("ev_bad_max", { a: EV_TOKENS.min, b: EV_TOKENS.max });
  return null;
}

async function loadEval(key) {
  const token = ++S.ev.loadToken;
  let data = null, gone = false;
  try {
    data = await api("/api/eval?key=" + encodeURIComponent(key));
  } catch (e) { gone = !!(e.body && e.body.code === "not_loaded"); /* else: no verification yet */ }
  if (token !== S.ev.loadToken || key !== S.key) return;
  S.ev.data = data && typeof data === "object" ? data : null;
  S.ev.gone = gone;
  if (S.model) { renderEvResult(); renderCurve(); }   // pruned candidates are the curve's local series
}
// select: path of a fresh export to tick (it is usually the next thing to check).
async function loadEvCands(key, select) {
  if (!S.model || !isLocalGguf(S.model) || (S.model.files || []).length > 1) return;
  const token = ++S.ev.candToken;
  let c = null, err = "";
  try { c = await api("/api/eval/candidates?key=" + encodeURIComponent(key)); } catch (e) { err = e.message; }
  if (token !== S.ev.candToken || key !== S.key) return;
  S.ev.cands = c && Array.isArray(c.candidates) ? c : null;
  S.ev.candErr = S.ev.cands ? "" : err || t("ev_cands_err");
  if (S.ev.cands) {
    const list = S.ev.cands.candidates, ids = new Set(list.map((x) => x.id));
    for (const id of [...S.ev.sel]) if (!ids.has(id)) S.ev.sel.delete(id);
    const want = select ? ("file:" + select).toLowerCase() : null;
    const pick = want ? list.find((x) => x.id.toLowerCase() === want) : null;
    if (pick && S.ev.sel.size < EV_MAX_CANDS) S.ev.sel.add(pick.id);
    else if (!S.ev.sel.size && !S.ev.touched) {
      const newest = list.find((x) => x.export);   // exports come first, newest first
      if (newest) S.ev.sel.add(newest.id);
    }
  }
  if (S.model) renderEvInputs();
}
async function addEvFiles(list) {
  const errs = [];
  for (const f of list) {
    if (f.size > MEAS_FILE_MAX) { errs.push(t("meas_file_big", { f: f.name })); continue; }
    let dec;
    try { dec = await decodeFile(f); } catch { errs.push(t("meas_file_err", { f: f.name })); continue; }
    const { texts, error, skipped } = fileTexts(f.name, dec.text);
    if (error) { errs.push(t(error, { f: f.name })); continue; }
    if (dec.legacy) errs.push(t("meas_file_enc", { f: f.name }));
    if (skipped) errs.push(t("meas_file_skip", { f: f.name, n: num(skipped, 0) }));
    S.ev.files.push({ name: f.name, texts, chars: texts.reduce((a, s) => a + s.length, 0) });
  }
  S.ev.fileMsg = errs.join(" · ");
  if (S.model) renderEvInputs();
}
function removeEvFile(i) {
  S.ev.files.splice(i, 1);
  S.ev.fileMsg = "";
  renderEvInputs();
  $("ev-files-btn").focus();
}
function insertEvSamples() {
  const box = $("ev-prompts"), cur = box.value.trim();
  box.value = (cur ? cur + "\n---\n" : "") + EV_SAMPLES;
  renderEvInputs();
  box.focus();
}

function renderEval() {
  const panel = $("eval-panel");
  if (!S.model || !expertLayers().length) { panel.hidden = true; return; }
  panel.hidden = false;
  const eng = S.engine;
  $("ev-engine").textContent = eng && eng.ok ? t("meas_engine_ok", { l: eng.label }) : "";
  renderEvInputs();
  renderEvStatus();
  renderEvResult();
}
function renderEvCands() {
  const box = $("ev-cands"), c = S.ev.cands, running = S.ev.running, m = S.model;
  const unsupported = !isLocalGguf(m) || (m.files || []).length > 1;
  $("ev-refresh").disabled = running || unsupported;
  if (unsupported) { box.replaceChildren(el("p", { class: "muted small", text: t(isLocalGguf(m) ? "ev_multi" : "ev_no_local") })); return; }
  if (!c) { box.replaceChildren(el("p", { class: "muted small", text: S.ev.candErr || t("ev_cands_wait") })); return; }
  const r = c.reference || {};
  const head = el("p", { class: "muted small ev-ref", text: t("ev_ref", { f: modelStem(), e: r.experts ?? "?", k: r.used ?? "?", s: fmtBytes(r.size) }) });
  if (!c.candidates.length) { box.replaceChildren(head, el("p", { class: "muted small", text: t("ev_no_cands") })); return; }
  const full = S.ev.sel.size >= EV_MAX_CANDS;
  box.replaceChildren(head, ...c.candidates.map((x, i) => {
    const on = S.ev.sel.has(x.id), id = "ev-c-" + i;
    return el("label", { class: "check ev-cand", for: id },
      el("input", { id, type: "checkbox", checked: on ? "" : null, disabled: running || (full && !on) ? "" : null,
        onchange: (ev) => {
          S.ev.touched = true;
          if (ev.target.checked) S.ev.sel.add(x.id); else S.ev.sel.delete(x.id);
          renderEvInputs();
          const again = $(id);
          if (again) again.focus();
        } }),
      el("span", null, el("span", { class: "mono", text: x.file || x.label }), x.export ? el("span", { class: "chip exp", text: t("ev_export") }) : null,
        el("span", { class: "muted", text: " " + t("ev_cand_info", { e: x.experts ?? "?", s: fmtBytes(x.size), d: fmtDate(x.mtime) }) })));
  }));
}
function renderEvInputs() {
  if (!S.model) return;
  renderEvCands();
  const st = evTextStats(), prompts = evPrompts(), why = evBlocker(st, prompts), running = S.ev.running;
  $("ev-count").textContent = tn("ev_count", st.n, { c: num(st.chars, 0), t: num(Math.round(st.chars / 4), 0), p: num(prompts.length, 0) });
  $("ev-filelist").replaceChildren(...S.ev.files.map((f, i) => el("span", { class: "chip file-chip" },
    tn("meas_file_chip", f.texts.length, { f: f.name }),
    el("button", { type: "button", class: "chip-x", "aria-label": t("meas_file_rm", { f: f.name }), title: t("meas_file_rm", { f: f.name }),
      text: "×", disabled: running ? "" : null, onclick: () => removeEvFile(i) }))));
  $("ev-file-msg").textContent = S.ev.fileMsg || "";
  for (const id of ["ev-text", "ev-files-btn", "ev-prompts", "ev-samples", "ev-max", "ev-control", "ev-rerun"]) $(id).disabled = running;
  $("ev-max").setAttribute("aria-invalid", String(evMaxTokens() == null));
  $("ev-go").disabled = running || !!why;
  const name = S.ev.runName || "?";
  let note = "";
  if (S.ev.notice === "busy") note = running ? t("ev_busy", { name }) : t("ev_busy_done");
  else if (running && S.ev.notice === "attached") note = t("ev_attached", { name });
  else if (running && S.ev.runKey !== S.key) note = t("ev_other", { name });
  $("ev-notice").hidden = !note;
  $("ev-notice").textContent = note;
  const est = !why && !running ? evEstimate(st, prompts) : null;
  const long = est != null && est > EV_LONG_S;
  $("ev-why").textContent = running ? "" : why || (t(long ? "ev_est_long" : "ev_est", { d: fmtDur(est) }) + " " + t("ev_ready"));
  $("ev-why").classList.toggle("err-text", long);
}
function evStepText(st) {
  if (!st || typeof st !== "object") return t("job_start");
  let s = [`${(Number(st.model) || 0) + 1}/${Number(st.of) || 1}`, String(st.label || "?"), t("ev_st_" + st.stage)].join(" · ");
  const total = Number(st.total) || 0, done = Number(st.done) || 0;
  if (total) {
    s += ": " + (st.stage === "ppl" ? t("ev_tokens", { d: num(done, 0), n: num(total, 0) })
      : num(Math.min(total, Math.floor(done) + 1), 0) + " / " + num(total, 0));
  }
  return s;
}
function renderEvStatus() {
  const running = S.ev.running;
  $("ev-status").hidden = !running;
  $("ev-cancel").hidden = !running;
  $("ev-cancel").disabled = !running || !S.ev.job || S.ev.cancelling;
  if (running) {
    const p = Math.round(100 * Math.min(1, Math.max(0, S.ev.frac || 0)));
    $("ev-fill").style.width = p + "%";
    $("ev-bar").setAttribute("aria-valuenow", String(p));
    $("ev-msg").textContent = evStepText(S.ev.step) + ` · ${p}%` + (S.ev.eta != null ? " · " + t("ev_eta", { d: fmtDur(S.ev.eta) }) : "");
  }
  const err = $("ev-error"), cancelled = S.ev.error === "cancelled";
  err.hidden = !S.ev.error;
  err.classList.toggle("error", !cancelled);
  err.classList.toggle("muted", cancelled);
  err.setAttribute("role", cancelled ? "status" : "alert");
  const other = S.ev.errorKey && S.ev.errorKey !== S.key;
  const label = other ? t("ev_err_of", { name: S.ev.errorName || "?" }) : t("ev_err");
  err.textContent = cancelled ? (other ? label + ": " : "") + t("ev_cancelled") : S.ev.error ? label + ": " + S.ev.error : "";
}
function evRec() {
  const d = S.ev.data;
  return d && d.key === S.key && d.result && Array.isArray(d.result.models) && d.result.models.length ? d : null;
}
// One perplexity cell: the value for the original, else the change with its 90% band.
function evGroupCell(m, ref, g) {
  const v = m.groups && m.groups[g];
  if (!v || v.ppl == null) return el("td", { class: "num muted", text: "–" });
  const tip = [t("ev_ppl_tip", { p: num(v.ppl, 3), n: num(v.tokens || 0, 0) })];
  if (m.reference) return el("td", { class: "num", text: num(v.ppl, 2), title: tip.join("\n") });
  // per-token perplexity over different token streams is not comparable
  if (m.kl_status === "tokens_differ") return el("td", { class: "num muted", text: "n/a", title: t("ev_tokens_differ") });
  const p = m.paired && m.paired[g];
  if (!p) {
    const r = ref && ref.groups && ref.groups[g];
    const d = r && r.ppl ? (v.ppl / r.ppl - 1) * 100 : null;
    return el("td", { class: "num", text: fmtDelta(d), title: tip.join("\n") });
  }
  const unclear = p.clear === false;
  if (unclear) tip.push(t("ev_noise"));
  if (p.dppl_lo != null) tip.push(t("ev_band_tip", { a: fmtDelta(p.dppl_lo), b: fmtDelta(p.dppl_hi) }));
  return el("td", { class: "num" + (unclear ? " noise" : ""), title: tip.join("\n") },
    el("div", { text: (unclear ? "≈ " : "") + fmtDelta(p.dppl) }),
    el("div", { class: "band", text: p.dppl_lo != null ? fmtDelta(p.dppl_lo) + " … " + fmtDelta(p.dppl_hi) : t("ev_no_band") }));
}
function evAgreeCell(m, g) {
  const v = m.groups && m.groups[g];
  if (m.reference) return el("td", { class: "num muted", text: "–" });
  if (m.kl_status === "tokens_differ") return el("td", { class: "num muted", text: "n/a", title: t("ev_tokens_differ") });
  if (!v || v.agree == null) return el("td", { class: "num muted", text: "–" });
  const p = (m.paired && m.paired[g]) || {};
  return el("td", { class: "num", title: p.agree_lo != null ? t("ev_band_tip", { a: pct(p.agree_lo, 1), b: pct(p.agree_hi, 1) }) : null },
    pct(v.agree, 1));
}
function evKlCell(m, g) {
  const v = m.groups && m.groups[g];
  if (m.reference) return el("td", { class: "num muted", text: "–" });
  if (m.kl_status === "tokens_differ") return el("td", { class: "num muted", text: "n/a", title: t("ev_tokens_differ") });
  if (!v || v.kl == null) return el("td", { class: "num muted", text: "–" });
  const p = (m.paired && m.paired[g]) || {};
  const tip = [t("ev_kl_tip", { k: num(v.kl, 4), b: num(v.kl_bound ?? 0, 4), c: pct(v.cover ?? 0, 1) })];
  if (p.kl_lo != null) tip.push(t("ev_band_tip", { a: num(p.kl_lo, 4), b: num(p.kl_hi, 4) }));
  return el("td", { class: "num", title: tip.join("\n") }, num(v.kl, v.kl < 0.1 ? 3 : 2));
}
function evAnsCell(m, hasExpect) {
  if (m.passed == null && !(m.answers || []).length) return el("td", { class: "num muted", text: "–" });
  const parts = [hasExpect ? t("ev_ans_count", { p: m.passed ?? 0, c: m.checked ?? 0 }) : t("ev_ans_none")];
  if (m.undecided) parts.push(t("ev_ans_cut", { n: m.undecided }));
  if (m.failed_requests) parts.push(t("ev_ans_fail", { n: m.failed_requests }));
  return el("td", { class: "num" }, parts.join(" · "));
}
const EV_BUSY_LIMIT = 0.10;   // evaluate.BUSY_OTHER_LIMIT
function evDisturbed(m) {
  const b = m.speed && m.speed.busy_other;
  return Number.isFinite(b) && b > EV_BUSY_LIMIT;
}
function evSpeedCell(m) {
  const sp = m.speed;
  if (!sp) return el("td", { class: "num muted", text: "–", title: m.speed_error || null });
  const tip = [t("ev_speed_tip", { a: num(sp.prompt_tps_min ?? 0, 1), b: num(sp.prompt_tps_max ?? 0, 1), c: num(sp.gen_tps_min ?? 0, 1),
    d: num(sp.gen_tps_max ?? 0, 1), n: sp.runs ?? 1, e: m.answer_tps != null ? num(m.answer_tps, 1) : "–" })];
  const bad = evDisturbed(m);
  if (bad) tip.push(t("ev_disturbed", { p: pct(sp.busy_other, 1) }));
  return el("td", { class: "num" + (bad ? " noise" : ""), title: tip.join("\n") },
    (bad ? "⚠ " : "") + `${sp.prompt_tps != null ? num(sp.prompt_tps, 0) : "–"} / ${sp.gen_tps != null ? num(sp.gen_tps, 1) : "–"}`);
}
function evMemCell(m, ram) {
  const mem = m.memory || {};
  if (m.need == null) return el("td", { class: "num muted", text: "–" });
  const tip = [t("ev_mem_tip", { p: fmtBytes(mem.private), f: mem.mapped != null ? fmtBytes(mem.mapped) : "?", s: fmtBytes(m.size), m: fmtBytes(ram) })];
  if (m.need_upper) tip.push(t("ev_mem_upper"));
  return el("td", { class: "num", title: tip.join("\n") },
    (m.need_upper ? "≤ " : "") + fmtBytes(m.need) + " · " +
    (m.fits ? "✓ " + t("ev_fits") : m.fits == null ? "? " + t("ev_fit_unknown") : "✗ " + t("ev_nofit")));
}
function renderEvResult() {
  const box = $("ev-result"), d = evRec();
  if (!d) {
    box.hidden = true;
    $("ev-none").hidden = S.ev.running;
    $("ev-none").textContent = S.ev.gone ? t("ev_gone") : t("ev_none");
    return;
  }
  $("ev-none").hidden = true;
  box.hidden = false;
  const res = d.result, models = res.models, ref = models.find((m) => m.reference) || null;
  const groups = res.groups || {}, tg = groups.task_new ? "task_new" : "task";
  const nPrompts = Array.isArray(d.prompts) ? d.prompts.length : 0;
  const hasExpect = (d.prompts || []).some((p) => p && Array.isArray(p.expect) && p.expect.length);
  $("ev-summary").textContent = d.running
    ? t("ev_summary_live", { d: d.started || "?", n: num(d.n_texts || 0, 0), p: num(nPrompts, 0), m: d.max_tokens ?? "?" })
    : t("ev_summary", { d: d.created || "?", n: num(d.n_texts || 0, 0), p: num(nPrompts, 0), m: d.max_tokens ?? "?",
      e: res.engine || "?", th: res.threads ?? "?" });
  // notes above the table
  const notes = [];
  const warn = (text) => notes.push(el("p", { class: "note warn", text }));
  const ok = (text) => notes.push(el("p", { class: "note ok", text }));
  if (d.running) ok(t("ev_live"));
  else if (S.ev.running && S.ev.runKey === S.key) ok(t("ev_prev"));   // the new run has no finished model yet
  if (d.stopped) {
    // done = finished models: the cancel came during the next one
    if (d.stopped.reason === "cancelled") ok(t("ev_stopped_c", { k: Math.min((Number(d.stopped.done) || 0) + 1, d.stopped.of), n: d.stopped.of }));
    else warn(t("ev_stopped_e", { k: d.stopped.done, n: d.stopped.of, err: d.stopped.error || "?" }));
  }
  const ov = res.overlap || {};
  if (ov.of && ov.seen === ov.of) warn(t("ev_overlap_all", { n: num(ov.of, 0) }));
  else if (ov.seen) ok(t(d.overlap_known === false ? "ev_overlap_some_unknown" : "ev_overlap_some",
    { k: num(ov.seen, 0), n: num(ov.of, 0), m: num(ov.of - ov.seen, 0) }));
  // false: the texts of an earlier measurement are unknown (made before the text hashes, unreadable
  // or a cut list), so even the texts not flagged may have been measured; null: nothing measured
  else if (d.overlap_known === false) ok(t("ev_overlap_unknown"));
  if (Array.isArray(d.changed) && d.changed.length) warn(t("ev_changed", { f: d.changed.map(measName).join(", ") }));
  if (nPrompts && nPrompts < EV_FEW_PROMPTS) ok(t("ev_few_prompts", { n: EV_FEW_PROMPTS }));
  if (models.some(evDisturbed)) warn(t("ev_busy_cpu"));
  $("ev-notes").replaceChildren(...notes);
  // comparison table
  const cols = [
    ["ev_h_model", null],
    [tg !== "task_new" ? "ev_h_task" : d.overlap_known === false ? "ev_h_task_rest" : "ev_h_task_new", "ev_h_task_tip"],
    groups.control_en ? ["ev_h_en", "ev_h_ctrl_tip"] : null, groups.control_hu ? ["ev_h_hu", "ev_h_ctrl_tip"] : null,
    ["ev_h_agree", "ev_h_agree_tip"], ["ev_h_kl", "ev_h_kl_tip"], ["ev_h_ans", null], ["ev_h_speed", "ev_h_speed_tip"], ["ev_h_mem", "ev_h_mem_tip"],
  ].filter(Boolean);
  const head = el("tr", null, cols.map(([k, tip], i) => el("th", { scope: "col", class: i ? "num" : null, title: tip ? t(tip) : null }, t(k), tip ? el("span", { class: "q", "aria-hidden": "true", text: " ⓘ" }) : null)));
  const rows = models.map((m) => {
    const delta = !m.reference && ref && ref.size && m.size ? " (" + fmtDelta((m.size / ref.size - 1) * 100) + ")" : "";
    const name = el("td", { class: "ev-name" }, el("div", { class: "mono", text: m.label || "?" }),
      m.reference ? el("span", { class: "chip exp", text: t("ev_ref_chip") }) : null,
      el("div", { class: "muted small", text: t("ev_model_info", { s: fmtBytes(m.size), d: delta, e: m.experts ?? "?" }) }),
      m.cached ? el("div", { class: "muted small", text: t("ev_cached", { d: m.cached }) }) : null,
      m.refresh_error ? el("div", { class: "small err-text wrap", text: t("ev_refresh_failed", { e: m.refresh_error }) }) : null);
    const g = () => {
      const out = [evGroupCell(m, ref, tg)];
      if (groups.control_en) out.push(evGroupCell(m, ref, "control_en"));
      if (groups.control_hu) out.push(evGroupCell(m, ref, "control_hu"));
      return out;
    };
    if (m.error) {
      // a failure after the perplexity pass keeps the quality numbers; only the rest is missing
      if (m.error_stage === "serve" && m.groups) {
        return el("tr", { class: "err-row" }, name, g(), evAgreeCell(m, tg), evKlCell(m, tg),
          el("td", { colspan: "3", class: "err-text wrap", text: t("ev_err_serve", { e: m.error }) }));
      }
      return el("tr", { class: "err-row" }, name, el("td", { colspan: String(cols.length - 1), class: "err-text wrap", text: t("ev_err_row", { e: m.error }) }));
    }
    return el("tr", { class: m.reference ? "ref" : null }, name, g(), evAgreeCell(m, tg), evKlCell(m, tg), evAnsCell(m, hasExpect),
      evSpeedCell(m), evMemCell(m, res.ram));
  });
  $("ev-table").replaceChildren(el("thead", null, head), el("tbody", null, rows));
  // the texts that got worst (a sub-task can collapse inside a fine average)
  const worst = models.filter((m) => !m.reference && Array.isArray(m.worst) && m.worst.length).map((m) =>
    el("p", { class: "ev-worst small" }, t("ev_worst", { m: m.label || "?" }), " ",
      m.worst.map((w, i) => [i ? " · " : "", el("span", { title: w.snippet || null }, `#${(w.text ?? 0) + 1} ${fmtDelta(w.dppl)}`),
        el("span", { class: "muted", text: " “" + String(w.snippet || "").slice(0, 40) + "…”" })])));
  $("ev-worst").replaceChildren(...worst);
  renderEvAnswers(d);
}
function renderEvAnswers(d) {
  const prompts = Array.isArray(d.prompts) ? d.prompts : [], models = d.result.models;
  $("ev-answers-wrap").hidden = !prompts.length;
  if (!prompts.length) { $("ev-answers").replaceChildren(); return; }
  const head = el("tr", null, el("th", { scope: "col", text: t("ev_h_prompt") }), models.map((m) => el("th", { scope: "col", class: "mono", text: m.label || "?" })));
  const rows = prompts.map((p, i) => el("tr", null,
    el("td", { class: "ans" }, el("div", { class: "ans-text", text: p.prompt }),
      p.expect && p.expect.length ? el("div", { class: "muted small", text: t("ev_expect", { e: p.expect.join(" · ") }) }) : null),
    models.map((m) => evAnswerCell(m.error && !(m.answers || [])[i] ? { error: m.error } : (m.answers || [])[i]))));
  $("ev-answers").replaceChildren(el("thead", null, head), el("tbody", null, rows));
}
function evAnswerCell(a) {
  if (!a) return el("td", { class: "ans muted", text: "–" });
  if (a.error) return el("td", { class: "ans err-text" }, t("ev_ans_err") + ": " + a.error);
  const kind = a.ok === true ? "good" : a.ok === false ? "bad" : a.undecided ? "cut" : null;
  const mark = { good: "✓ " + t("ev_ok"), bad: "✗ " + t("ev_bad"), cut: "? " + t("ev_cut") }[kind];
  const text = String(a.content || ""), long = text.length > 600;
  const thought = !text.trim() && typeof a.reasoning === "string" && a.reasoning.trim() ? a.reasoning : null;
  return el("td", { class: "ans" }, mark ? el("div", { class: "mark " + kind, text: mark }) : null,
    thought ? el("div", { class: "muted small", text: t("ev_reasoning_only"), title: thought.slice(0, 4000) }) : null,
    el("div", { class: "ans-text", text: long ? text.slice(0, 600) + "…" : text, title: long ? text.slice(0, 4000) : null }),
    a.truncated && !a.undecided ? el("div", { class: "muted small", text: t("ev_truncated") }) : null);
}

async function startEval() {
  if (S.ev.running || !S.model) return;
  const st = evTextStats(), prompts = evPrompts();
  if (evBlocker(st, prompts)) { renderEvInputs(); return; }
  const token = ++S.ev.token;
  Object.assign(S.ev, { running: true, frac: 0, step: null, eta: null, error: "", notice: "", job: null, cancelling: false,
    runKey: S.key, runName: modelStem(), ownFocus: document.activeElement === $("ev-go") });
  renderEvInputs();
  renderEvStatus();
  let job;
  try {
    const body = { key: S.key, candidates: [...S.ev.sel], texts: evTexts(), prompts, control: $("ev-control").checked,
      max_tokens: evMaxTokens(), rerun: $("ev-rerun").checked };
    job = (await api("/api/eval", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).job;
  } catch (e) {
    if (token !== S.ev.token) return;
    if (e.status === 409 && e.body && e.body.kind === "eval" && typeof e.body.job === "string") {
      // another verification runs (another tab, or started before a reload): follow it
      job = e.body.job;
      const k = typeof e.body.key === "string" ? e.body.key : null;
      Object.assign(S.ev, { notice: "busy", runKey: k, runName: k === S.key ? modelStem() : measName(k), ownFocus: false });
    } else {
      const gone = e.status === 404 && e.body && e.body.code === "not_loaded";
      const msg = gone ? t("ev_gone") : e.status === 409 && e.body && e.body.kind ? evBusyText(e.body.kind) : e.message;
      Object.assign(S.ev, { running: false, error: msg, errorKey: S.key, errorName: modelStem() });
      if (S.model) { renderEvInputs(); renderEvStatus(); }
      measFocus("ev-go");
      return;
    }
  }
  if (token !== S.ev.token) return;
  await followEval(job, token);
}
async function attachEval(running) {
  if (S.ev.running || !running || typeof running.job !== "string") return;
  const token = ++S.ev.token, k = typeof running.key === "string" ? running.key : null;
  Object.assign(S.ev, { running: true, frac: 0, step: null, eta: null, error: "", notice: "attached", job: null, cancelling: false,
    runKey: k, runName: k === S.key ? modelStem() : measName(k), ownFocus: false });
  await followEval(running.job, token);
}
async function followEval(job, token) {
  let seen = 0;
  try {
    S.ev.job = job;
    if (S.model) {
      renderEvInputs(); renderEvStatus(); renderEvResult();
      renderMeasInputs();   // the measurement and the export wait for the verification
      if (!$("plan-panel").hidden) renderExportGate(planStats());
    }
    if (S.ev.ownFocus) measFocus("ev-cancel");  // the start button just disabled itself
    let j;
    for (;;) {
      await sleep(1000);
      if (token !== S.ev.token) return;
      j = await api("/api/job?id=" + encodeURIComponent(job));
      if (token !== S.ev.token) return;
      if (j.status !== "running") break;
      S.ev.frac = Number(j.progress) || 0;
      S.ev.step = j.step && typeof j.step === "object" ? j.step : null;
      S.ev.eta = Number.isFinite(j.eta) ? j.eta : null;
      if (S.model) renderEvStatus();
      const done = Number(j.models_done) || 0;
      if (done !== seen) { seen = done; if (S.ev.runKey === S.key) loadEval(S.key); }   // rows as they come
    }
    if (j.status !== "done") throw Object.assign(new Error(j.error || j.status || "?"), { code: j.code });
  } catch (e) {
    if (token !== S.ev.token) return;
    S.ev.error = e.code === "cancelled" ? "cancelled" : e.message;
    S.ev.errorKey = S.ev.runKey;
    S.ev.errorName = S.ev.runName;
  } finally {
    if (token === S.ev.token) {
      const a = document.activeElement;
      const refocus = a === $("ev-cancel") || (S.ev.ownFocus && (!a || a === document.body));
      const key = S.ev.runKey;
      Object.assign(S.ev, { running: false, job: null, cancelling: false, ownFocus: false, step: null, eta: null });
      if (S.model) {
        renderEvInputs(); renderEvStatus();
        if (refocus) measFocus($("ev-go").disabled ? "ev-text" : "ev-go");
        renderMeasInputs();
        if (!$("plan-panel").hidden) renderExportGate(planStats());
      }
      if (key && key === S.key) loadEval(S.key);   // the final record, or the rows kept after a stop
    }
  }
}
async function cancelEval() {
  if (!S.ev.running || !S.ev.job || S.ev.cancelling) return;
  if (S.ev.notice && !window.confirm(t("confirm_cancel_eval", { name: S.ev.runName || "?" }))) return;
  S.ev.cancelling = true;
  if (document.activeElement === $("ev-cancel")) S.ev.ownFocus = true;
  renderEvStatus();
  try {
    await api("/api/eval/cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job: S.ev.job }) });
  } catch { S.ev.cancelling = false; renderEvStatus(); }
}
function saveEvJson() {
  const d = evRec();
  if (!d) return;
  const fname = modelStem().slice(0, 80) + "-ellenorzes.json";
  const url = URL.createObjectURL(new Blob([JSON.stringify(d, null, 1)], { type: "application/json" }));
  const a = el("a", { href: url, download: fname, hidden: "" });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

// ---------- imatrix import (milestone 5) ----------
// The quantizer's imatrix (or any imatrix file / Hugging Face link) becomes the model's routing
// record on the server (/api/imatrix): selection counts per expert, optionally the activity.
async function loadImxAuto(key) {
  const token = ++S.imx.autoToken;
  S.imx.auto = null;
  let a = null;
  try { a = await api("/api/imatrix/auto?key=" + encodeURIComponent(key)); } catch (e) { a = { available: false, reason: e.message }; }
  if (token !== S.imx.autoToken || key !== S.key) return;
  S.imx.auto = a && typeof a === "object" ? a : { available: false, reason: "?" };
  if (S.model) renderImx();
}
function imxBlocker() {
  if (S.meas.running && S.meas.runKey === S.key) return t("imx_busy_meas");
  return null;
}
// n layers x expert FFN width x E x 4 bytes (ffn_down in_sum2 per expert)
function imxActLabel() {
  const c = (S.model && S.model.config) || {}, E = modelE(), ffn = Number(c.expert_ffn) || 0, n = runLayers().length;
  if (!ffn || !E || !n) return t("imx_act");
  const per = ffn * E * 4;
  return t("imx_act_size", { l: fmtBin(per), s: fmtBin(per * n) });
}
function imxMsg(raw) {
  const m = /^Reading the imatrix: (\d+)\/(\d+)$/.exec(raw || "");
  if (m) return t("imx_prog", { d: num(Number(m[1]), 0), n: num(Number(m[2]), 0) });
  if (raw === "Reading the imatrix header") return t("imx_head");
  if (!raw || raw === "Starting") return t("job_start");
  return raw;
}
function renderImx() {
  if (!S.model) return;
  const x = S.imx, a = x.auto, running = x.running, why = imxBlocker();
  let info;
  if (!a) info = t("imx_auto_wait");
  else if (a.available) {
    info = t(String(a.source || "").startsWith("https://") ? "imx_auto_info" : "imx_auto_local",
      { file: a.file || "?", dataset: a.dataset || t("imx_unknown"), chunks: Number.isInteger(a.chunks) ? num(a.chunks, 0) : "?" });
  } else info = t("imx_auto_none", { reason: String(a.reason || "?").replace(/[.]$/, "") });
  $("imx-auto-info").textContent = info;
  $("imx-auto").disabled = running || !!why || !(a && a.available);
  $("imx-go").disabled = running || !!why;
  $("imx-src").disabled = running;
  $("imx-act").disabled = running;
  $("imx-act-label").textContent = imxActLabel();
  $("imx-why").textContent = running ? "" : why || t("imx_ready");
  $("imx-status").hidden = !running;
  $("imx-cancel").hidden = !running;
  $("imx-cancel").disabled = !running || !x.job || x.cancelling;
  if (running) {
    const p = Math.round(100 * Math.min(1, Math.max(0, x.frac || 0)));
    $("imx-fill").style.width = p + "%";
    $("imx-bar").setAttribute("aria-valuenow", String(p));
    $("imx-msg").textContent = `${t("imx_running", { name: x.name || "?" })} · ${imxMsg(x.msg)} · ${p}%`;
  }
  const note = running && x.notice === "attached" ? t("imx_attached", { name: x.name || "?" }) : "";
  $("imx-notice").hidden = !note;
  $("imx-notice").textContent = note;
  const err = $("imx-error"), cancelled = x.error === "cancelled", other = x.errorKey && x.errorKey !== S.key;
  err.hidden = !x.error;
  err.classList.toggle("error", !cancelled);
  err.classList.toggle("muted", cancelled);
  err.setAttribute("role", cancelled ? "status" : "alert");
  const label = other ? t("imx_err_of", { name: x.errorName || "?" }) : t("imx_err");
  err.textContent = cancelled ? (other ? label + ": " : "") + t("imx_cancelled") : x.error ? label + ": " + x.error : "";
}
async function startImx(auto) {
  if (S.imx.running || !S.model) return;
  if (imxBlocker()) { renderImx(); return; }
  let source = "auto";
  if (!auto) {
    source = $("imx-src").value.trim().replace(/^"(.*)"$/, "$1").trim();
    if (!source) {
      Object.assign(S.imx, { error: t("imx_no_src"), errorKey: S.key, errorName: modelStem() });
      renderImx();
      $("imx-src").focus();
      return;
    }
  }
  const d = S.meas.data;
  if (d && d.key === S.key && d.source !== "imatrix" && measResult()
      && !window.confirm(t("imx_replace", { d: d.created || "?", n: num(d.n_texts || 0, 0) }))) return;
  const token = ++S.imx.token, btn = auto ? "imx-auto" : "imx-go";
  Object.assign(S.imx, { running: true, frac: 0, msg: "", error: "", notice: "", job: null, cancelling: false, key: S.key,
    name: modelStem(), ownFocus: document.activeElement === $(btn) });
  renderImx();
  renderMeasInputs();
  let job;
  try {
    const body = { key: S.key, source, act: $("imx-act").checked };
    job = (await api("/api/imatrix", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).job;
  } catch (e) {
    if (token !== S.imx.token) return;
    if (e.status === 409 && e.body && e.body.kind === "imatrix" && typeof e.body.job === "string") {
      job = e.body.job;          // an import of this model is already running: follow it
      S.imx.notice = "attached";
    } else {
      const msg = e.status === 409 && e.body && e.body.kind === "measure" ? t("imx_busy_meas")
        : e.status === 404 && e.body && e.body.code === "not_loaded" ? t("meas_gone") : e.message;
      Object.assign(S.imx, { running: false, error: msg, errorKey: S.imx.key, errorName: S.imx.name });
      if (S.model) { renderImx(); renderMeasInputs(); measFocus(btn); }
      return;
    }
  }
  if (token !== S.imx.token) return;
  await followImx(job, token);
}
// Follow an import started elsewhere (reported by /api/engine after a page reload).
async function attachImx(running) {
  if (S.imx.running || !running || typeof running.job !== "string") return;
  const token = ++S.imx.token, k = typeof running.key === "string" ? running.key : null;
  Object.assign(S.imx, { running: true, frac: 0, msg: "", error: "", notice: "attached", job: null, cancelling: false,
    key: k, name: k === S.key ? modelStem() : measName(k), ownFocus: false });
  await followImx(running.job, token);
}
async function followImx(job, token) {
  try {
    S.imx.job = job;
    if (S.model) { renderImx(); renderMeasInputs(); }
    if (S.imx.ownFocus) measFocus("imx-cancel");
    let j;
    for (;;) {
      await sleep(700);
      if (token !== S.imx.token) return;
      j = await api("/api/job?id=" + encodeURIComponent(job));
      if (token !== S.imx.token) return;
      if (j.status !== "running") break;
      S.imx.frac = Number(j.progress) || 0;
      S.imx.msg = typeof j.message === "string" ? j.message : "";
      if (S.model) renderImx();
    }
    if (j.status !== "done") throw Object.assign(new Error(j.error || j.status || "?"), { code: j.code });
    if (S.imx.key === S.key) await loadMeasure(S.key);
  } catch (e) {
    if (token !== S.imx.token) return;
    S.imx.error = e.code === "cancelled" ? "cancelled" : e.message;
    S.imx.errorKey = S.imx.key;
    S.imx.errorName = S.imx.name;
  } finally {
    if (token === S.imx.token) {
      const a = document.activeElement;
      const refocus = a === $("imx-cancel") || (S.imx.ownFocus && (!a || a === document.body));
      Object.assign(S.imx, { running: false, job: null, cancelling: false, ownFocus: false });
      if (S.model) { renderImx(); renderMeasInputs(); if (refocus) measFocus($("imx-auto").disabled ? "imx-go" : "imx-auto"); }
    }
  }
}
async function cancelImx() {
  if (!S.imx.running || !S.imx.job || S.imx.cancelling) return;
  if (S.imx.notice && !window.confirm(t("confirm_cancel_other", { name: S.imx.name || "?" }))) return;
  S.imx.cancelling = true;
  if (document.activeElement === $("imx-cancel")) S.imx.ownFocus = true;
  renderImx();
  try {
    await api("/api/imatrix/cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ job: S.imx.job }) });
  } catch { S.imx.cancelling = false; renderImx(); }
}

// ---------- pruning curve (milestone 5) ----------
// results.json made by `python -m moeatlas curve` from llama-perplexity logs (moeatlas-curve/1, stored
// per model on the server) plus the local verification's pruned candidates as one more series.
const CV_SERIES = ["task", "general", "blind", "verify", "local"];
const CV_MARK = { task: "circle", general: "square", blind: "triangle", verify: "diamond", local: "ring" };
const CV_FILE_MAX = 4 << 20;
const SVGNS = "http://www.w3.org/2000/svg";
function sv(tag, attrs, ...kids) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) n.setAttribute(k, String(v));
  for (const c of kids.flat(Infinity)) if (c != null) n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return n;
}
const cvLabel = (s) => (CV_SERIES.includes(s) ? t("cv_s_" + s) : s);
const cvColor = (s) => (CV_SERIES.includes(s) ? `var(--s-${s})` : "var(--muted)");
async function loadCurve(key) {
  const token = ++S.curve.loadToken;
  let doc = null;
  try {
    const r = await api("/api/curve?key=" + encodeURIComponent(key));
    doc = r && r.doc && typeof r.doc === "object" ? r.doc : null;
  } catch { doc = null; }
  if (token !== S.curve.loadToken || key !== S.key) return;
  S.curve.doc = doc;
  if (S.model) renderCurve();
}
// Pruned local candidates: x = experts kept, KL and agreement on the task texts.
function cvLocalPoints() {
  const d = evRec();
  if (!d) return [];
  const models = d.result.models, ref = models.find((m) => m.reference);
  const E = ref && Number.isInteger(ref.experts) ? ref.experts : modelE();
  const tg = d.result.groups && d.result.groups.task_new ? "task_new" : "task";
  const out = [], seen = new Set();
  for (const m of models) {
    const g = m.groups && m.groups[tg];
    if (m.reference || !g || m.kl_status === "tokens_differ" || !Number.isInteger(m.experts) || !E || m.experts >= E) continue;
    if (seen.has(m.experts)) continue;    // one point per K: the first candidate
    seen.add(m.experts);
    out.push({ series: "local", k: m.experts, kld_mean: Number.isFinite(g.kl) ? g.kl : null,
      top1: Number.isFinite(g.agree) ? g.agree : null, label: m.label || "" });
  }
  return out;
}
const cvOrder = (s) => (CV_SERIES.indexOf(s) + 1) || 99;
const cvCmp = (a, b) => cvOrder(a) - cvOrder(b) || (a < b ? -1 : a > b ? 1 : 0);
// [{name, points (by K ascending, without failed points)}] in the fixed series order
function cvSeries() {
  const doc = S.curve.doc;
  const pts = (doc && Array.isArray(doc.points) ? doc.points : []).filter((p) => p && !p.error && Number.isInteger(p.k));
  const all = pts.concat(cvLocalPoints());
  return [...new Set(all.map((p) => p.series))].sort(cvCmp)
    .map((name) => ({ name, points: all.filter((p) => p.series === name).sort((a, b) => a.k - b.k) }));
}
function cvMarker(name, x, y, color) {
  const shape = CV_MARK[name] || "circle", st = `fill:${color};stroke:var(--card);stroke-width:1.5`;
  if (shape === "square") return sv("rect", { x: x - 4, y: y - 4, width: 8, height: 8, style: st });
  if (shape === "triangle") return sv("path", { d: `M${x} ${y - 5.5}L${x + 5} ${y + 3.5}L${x - 5} ${y + 3.5}Z`, style: st });
  if (shape === "diamond") return sv("path", { d: `M${x} ${y - 5.5}L${x + 5.5} ${y}L${x} ${y + 5.5}L${x - 5.5} ${y}Z`, style: st });
  if (shape === "ring") return sv("circle", { cx: x, cy: y, r: 4.5, style: `fill:var(--card);stroke:${color};stroke-width:2` });
  return sv("circle", { cx: x, cy: y, r: 4.5, style: st });
}
function cvTicks(lo, hi, log) {
  if (log) {
    const out = [], a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi));
    const steps = b - a <= 2 ? [1, 2, 5] : [1];
    for (let p = a; p <= b; p++) for (const s of steps) { const v = s * 10 ** p; if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
    return out;
  }
  const span = hi - lo, step = [1, 2, 5, 10, 20, 25, 50].find((s) => span / s <= 6) || 50, out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(v);
  return out;
}
// One chart. metric: "kld" (log y) or "top1" (percent, linear y). x = K on a log2 scale, largest K right.
function drawCurveChart(svg, series, metric) {
  const W = 480, H = 280, labels = series.length <= 4, padL = 52, padR = labels ? 96 : 16, padT = 12, padB = 40;
  const val = (p) => (metric === "kld" ? p.kld_mean : Number.isFinite(p.top1) ? p.top1 * 100 : null);
  const err = (p) => (metric === "kld" ? p.kld_err : Number.isFinite(p.top1_err) ? p.top1_err * 100 : null);
  const ok = (v) => Number.isFinite(v) && (metric !== "kld" || v > 0);
  const used = series.map((s) => ({ name: s.name, pts: s.points.filter((p) => ok(val(p))) })).filter((s) => s.pts.length);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg._pts = [];
  if (!used.length) { svg.replaceChildren(sv("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, "–")); return; }
  const ks = [...new Set(used.flatMap((s) => s.pts.map((p) => p.k)))].sort((a, b) => a - b);
  const kLo = ks[0], kHi = ks[ks.length - 1];
  const x = (k) => (kLo === kHi ? (padL + W - padR) / 2
    : padL + ((Math.log2(k) - Math.log2(kLo)) / (Math.log2(kHi) - Math.log2(kLo))) * (W - padL - padR));
  let lo = Infinity, hi = -Infinity;
  for (const s of used) for (const p of s.pts) {
    const v = val(p), e = Number.isFinite(err(p)) ? err(p) : 0;
    lo = Math.min(lo, metric === "kld" && v - e <= 0 ? v : v - e);
    hi = Math.max(hi, v + e);
  }
  if (metric === "kld") {
    lo = 10 ** Math.floor(Math.log10(lo)); hi = 10 ** Math.ceil(Math.log10(hi));
    if (hi <= lo) hi = lo * 10;
  } else {
    lo = Math.max(0, Math.floor((lo - 1) / 5) * 5); hi = Math.min(100, Math.ceil((hi + 1) / 5) * 5);
    if (hi <= lo) { lo = Math.max(0, lo - 5); hi = Math.min(100, hi + 5); }
  }
  const y = metric === "kld"
    ? (v) => padT + (1 - (Math.log10(v) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo))) * (H - padT - padB)
    : (v) => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
  const yc = (v) => Math.min(H - padB, Math.max(padT, y(metric === "kld" ? Math.max(v, lo) : v)));
  const kids = [];
  for (const v of cvTicks(lo, hi, metric === "kld")) {
    kids.push(sv("line", { x1: padL, x2: W - padR, y1: y(v), y2: y(v), style: "stroke:var(--line);stroke-width:1" }));
    kids.push(sv("text", { x: padL - 6, y: y(v) + 4, "text-anchor": "end" }, metric === "kld" ? sig(v, 2) : num(v, 0)));
  }
  for (const k of ks) {
    kids.push(sv("line", { x1: x(k), x2: x(k), y1: H - padB, y2: H - padB + 4, style: "stroke:var(--muted);stroke-width:1" }));
    kids.push(sv("text", { x: x(k), y: H - padB + 16, "text-anchor": "middle" }, String(k)));
  }
  kids.push(sv("line", { x1: padL, x2: W - padR, y1: H - padB, y2: H - padB, style: "stroke:var(--muted);stroke-width:1" }));
  kids.push(sv("text", { x: (padL + W - padR) / 2, y: H - 6, "text-anchor": "middle" }, t("cv_x")));
  const ends = [];
  for (const s of used) {
    const color = cvColor(s.name);
    const d = s.pts.map((p, i) => `${i ? "L" : "M"}${x(p.k).toFixed(1)} ${y(val(p)).toFixed(1)}`).join("");
    kids.push(sv("path", { d, style: `fill:none;stroke:${color};stroke-width:2;stroke-linejoin:round` }));
    for (const p of s.pts) {
      const v = val(p), e = err(p), px = x(p.k), py = y(v);
      if (Number.isFinite(e) && e > 0) {
        const a = yc(v - e), b = yc(v + e);
        kids.push(sv("path", { d: `M${px} ${a}L${px} ${b}M${px - 3} ${a}L${px + 3} ${a}M${px - 3} ${b}L${px + 3} ${b}`,
          style: `fill:none;stroke:${color};stroke-width:1.5` }));
      }
      kids.push(cvMarker(s.name, px, py, color));
      svg._pts.push({ x: px, y: py, s: s.name, p });
    }
    const last = s.pts[s.pts.length - 1];
    ends.push({ name: s.name, color, x: x(last.k), y: y(val(last)) });
  }
  if (labels) {
    // direct labels at the right end of each line, pushed apart so they never overlap
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 13);
    const over = ends.length ? ends[ends.length - 1].y - (H - padB) : 0;
    if (over > 0) for (const e of ends) e.y -= over;
    for (const e of ends) kids.push(sv("text", { x: e.x + 9, y: e.y + 4, style: `fill:${e.color};font-weight:600` }, cvLabel(e.name)));
  }
  svg.replaceChildren(...kids);
}
function cvFmt(v, e, pctMode) {
  if (!Number.isFinite(v)) return "–";
  const f = pctMode ? (z) => num(z * 100, 1) + "%" : (z) => sig(z, 3);
  return f(v) + (Number.isFinite(e) && e > 0 ? " ± " + f(e) : "");
}
function cvTipLines(s, p) {
  const out = [el("b", { text: `${cvLabel(s)} · K = ${p.k}` })];
  if (p.label) out.push(el("div", { class: "mono", text: p.label }));
  out.push(el("div", { text: t("cv_tip_kld", { v: cvFmt(p.kld_mean, p.kld_err) }) }));
  out.push(el("div", { text: t("cv_tip_top1", { v: cvFmt(p.top1, p.top1_err, true) }) }));
  if (Number.isFinite(p.ppl_ratio)) out.push(el("div", { text: t("cv_tip_ppl", { v: cvFmt(p.ppl_ratio, p.ppl_ratio_err) }) }));
  return out;
}
function cvHover(ev) {
  const svg = ev.currentTarget, tip = $("tip"), pts = svg._pts || [];
  const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
  if (!pts.length || !r.width || !vb || !vb.width) { tip.hidden = true; return; }
  const mx = ((ev.clientX - r.left) / r.width) * vb.width, my = ((ev.clientY - r.top) / r.height) * vb.height;
  let best = null, bd = 18 * 18;
  for (const q of pts) { const d = (q.x - mx) ** 2 + (q.y - my) ** 2; if (d < bd) { bd = d; best = q; } }
  if (!best) { tip.hidden = true; return; }
  tip.replaceChildren(...cvTipLines(best.s, best.p));
  tip.hidden = false;
  placeTip(ev.clientX, ev.clientY);
}
function cvLegend(series) {
  return series.map((s) => {
    const c = cvColor(s.name);
    const icon = sv("svg", { width: 26, height: 12, viewBox: "0 0 26 12", "aria-hidden": "true" },
      sv("line", { x1: 1, x2: 25, y1: 6, y2: 6, style: `stroke:${c};stroke-width:2` }), cvMarker(s.name, 13, 6, c));
    return el("span", { class: "cv-key" }, icon, cvLabel(s.name));
  });
}
function cvSettingsText(doc) {
  if (!doc) return "";
  const st = doc.settings || {}, mc = doc.machine || {}, base = doc.base || {}, parts = [];
  if (Number.isFinite(base.ppl)) parts.push(t("cv_base", { p: cvFmt(base.ppl, base.ppl_err) }));
  if (Number.isInteger(st.ctx)) parts.push(t("cv_set_ctx", { c: st.ctx }));
  if (Number.isInteger(st.eval_tokens)) parts.push(t("cv_set_tok", { n: num(st.eval_tokens, 0) }));
  if (typeof st.virtual === "boolean") parts.push(t(st.virtual ? "cv_set_virtual" : "cv_set_real"));
  if (st.llama_build) parts.push(t("cv_set_build", { b: st.llama_build }));
  const mach = [mc.gpu, Number.isFinite(mc.ram_gb) ? num(mc.ram_gb, 0) + " GB RAM" : "", Number.isInteger(mc.cpus) ? mc.cpus + " CPU" : "", mc.cpu]
    .filter((v) => typeof v === "string" && v).join(", ");
  if (mach) parts.push(t("cv_set_machine", { m: mach }));
  if (doc.created) parts.push(t("cv_created", { d: doc.created }));
  return parts.join(" · ");
}
function renderCvTable(doc) {
  const pts = (doc && Array.isArray(doc.points) ? doc.points : []).filter((p) => p && Number.isInteger(p.k)).concat(cvLocalPoints());
  const tdN = (v) => el("td", { class: "num", text: v });
  const rows = pts.slice().sort((a, b) => cvCmp(a.series, b.series) || b.k - a.k).map((p) => {
    const name = el("td", null, el("span", { class: "dot", style: { background: cvColor(p.series) } }), cvLabel(p.series),
      p.label ? el("div", { class: "muted small mono", text: p.label }) : null);
    if (p.error) return el("tr", null, name, tdN(String(p.k)), el("td", { colspan: "7", class: "err-text wrap", text: String(p.error) }));
    return el("tr", null, name, tdN(String(p.k)), tdN(cvFmt(p.kld_mean, p.kld_err)), tdN(cvFmt(p.kld_median)), tdN(cvFmt(p.kld_p99)),
      tdN(cvFmt(p.top1, p.top1_err, true)), tdN(cvFmt(p.ppl, p.ppl_err)), tdN(cvFmt(p.ppl_ratio, p.ppl_ratio_err)),
      tdN(Number.isFinite(p.seconds) ? fmtDur(p.seconds) : "–"));
  });
  const head = el("tr", null, ["cv_h_series", "K", "cv_h_kld", "cv_h_med", "cv_h_p99", "cv_h_top1", "cv_h_ppl", "cv_h_ratio", "cv_h_time"]
    .map((k, i) => el("th", { scope: "col", class: i ? "num" : null, text: k === "K" ? "K" : t(k) })));
  $("cv-table").replaceChildren(el("thead", null, head), el("tbody", null, rows));
}
function renderCurve() {
  const panel = $("curve-panel");
  if (!S.model || !expertLayers().length) { panel.hidden = true; return; }
  panel.hidden = false;
  const doc = S.curve.doc, series = cvSeries();
  const has = series.length > 0 || !!(doc && Array.isArray(doc.points) && doc.points.length);
  $("cv-msg").textContent = S.curve.msg || "";
  $("cv-msg").classList.toggle("err-text", !!S.curve.err);
  $("cv-clear").hidden = !doc;
  $("cv-clear").disabled = S.curve.busy;
  $("cv-load").disabled = S.curve.busy;
  $("cv-empty").hidden = has;
  $("cv-empty").textContent = has ? "" : t("cv_empty");
  $("cv-body").hidden = !has;
  const tb = $("cv-table-btn");
  tb.hidden = !has;
  tb.classList.toggle("on", S.curve.table);
  tb.setAttribute("aria-pressed", String(S.curve.table));
  if (!has) return;
  $("cv-settings").textContent = cvSettingsText(doc);
  const notes = [], repo = doc && doc.model && typeof doc.model.repo === "string" ? doc.model.repo.toLowerCase() : "";
  const src = String(S.model.source || "").toLowerCase();
  if (repo && src.startsWith("hf-gguf:") && src.slice(8) !== repo && !src.slice(8).startsWith(repo + "/") && !src.slice(8).startsWith(repo + "@")) {
    notes.push(el("p", { class: "note warn", text: t("cv_other_repo", { r: doc.model.repo }) }));
  }
  if (doc && doc.base && doc.base.error) notes.push(el("p", { class: "note warn", text: t("cv_base_err", { e: doc.base.error }) }));
  for (const n of (doc && Array.isArray(doc.notes) ? doc.notes : []).filter((s) => typeof s === "string")) {
    notes.push(el("p", { class: "muted small", text: n }));
  }
  $("cv-notes").replaceChildren(...notes);
  drawCurveChart($("cv-kld"), series, "kld");
  drawCurveChart($("cv-top1"), series, "top1");
  $("cv-legend").replaceChildren(...cvLegend(series));
  $("cv-table-wrap").hidden = !S.curve.table;
  if (S.curve.table) renderCvTable(doc);
}
async function postCurve(payload) {
  const key = S.key;
  S.curve.busy = true;
  renderCurve();
  try {
    const r = await api("/api/curve", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key, ...payload }) });
    if (key !== S.key) return;
    S.curve.doc = r && r.doc && typeof r.doc === "object" ? r.doc : null;
    const n = S.curve.doc && Array.isArray(S.curve.doc.points) ? S.curve.doc.points.length : 0;
    S.curve.msg = payload.action === "clear" ? t("cv_removed") : t("cv_loaded", { n: num(n, 0) });
    S.curve.err = false;
  } catch (e) {
    if (key !== S.key) return;
    S.curve.msg = t("cv_err", { e: e.message });
    S.curve.err = true;
  } finally {
    S.curve.busy = false;
    if (S.model) renderCurve();
  }
}
async function loadCurveFile(file) {
  if (!file || !S.model) return;
  const key = S.key;
  const fail = (k) => { S.curve.msg = t(k); S.curve.err = true; renderCurve(); };
  if (file.size > CV_FILE_MAX) { fail("cv_too_big"); return; }
  let text;
  try { text = await file.text(); } catch { fail("cv_read"); return; }
  if (key !== S.key) return;
  let doc;
  try { doc = JSON.parse(text.replace(/^﻿/, "")); } catch { fail("cv_json"); return; }
  if (doc === null || typeof doc !== "object" || Array.isArray(doc)) { fail("cv_object"); return; }
  await postCurve({ doc });
}
function clearCurve() {
  if (!S.curve.doc || S.curve.busy || !window.confirm(t("cv_confirm_clear"))) return;
  postCurve({ action: "clear" });
}

function wire() {
  // Choosing a preset only fills the input; loading needs an explicit Load click or Enter.
  $("preset").onchange = () => { const v = $("preset").value; if (v) $("src").value = v; else $("src").focus(); };
  $("src").oninput = () => syncPreset($("src").value.trim());
  $("load").onclick = () => startLoad();
  $("reload").onclick = () => {
    if (S.loading || !$("src").value.trim()) return;
    if (window.confirm(t("reload_confirm"))) startLoad(true);
  };
  $("src").onkeydown = (e) => { if (e.key === "Enter" && !e.isComposing) startLoad(); };
  $("by-params").onclick = () => { S.mode = "params"; renderCatbar(); renderLayerList(); };
  $("by-bytes").onclick = () => { S.mode = "bytes"; renderCatbar(); renderLayerList(); };
  $("mode-inspect").onclick = () => setGridMode("inspect");
  $("mode-prune").onclick = () => setGridMode("prune");
  const grid = $("d-grid"), tip = $("tip");
  grid.addEventListener("mousemove", (ev) => {
    const c = ev.target.closest(".cell");
    if (!c) { tip.hidden = true; return; }
    const e = expertById(Number(c.dataset.id));
    if (!e) return;
    tip.replaceChildren(expertTip(e));
    tip.hidden = false;
    placeTip(ev.clientX, ev.clientY);
  });
  grid.addEventListener("mouseleave", () => { tip.hidden = true; });
  grid.addEventListener("click", (ev) => {
    const c = ev.target.closest(".cell");
    if (c) activateCell(c);
  });
  grid.addEventListener("keydown", (ev) => {
    const c = ev.target.closest(".cell");
    if (!c) return;
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); activateCell(c); return; }
    const cells = [...grid.querySelectorAll(".cell")], i = cells.indexOf(c), cols = Number(grid.dataset.cols) || 1;
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[ev.key];
    const j = step !== undefined ? i + step : ev.key === "Home" ? 0 : ev.key === "End" ? cells.length - 1 : null;
    if (j === null) return;
    ev.preventDefault();
    if (j >= 0 && j < cells.length) setGridFocus(cells[j], true);
  });
  // Keyboard focus shows the same tooltip as hovering.
  grid.addEventListener("focusin", (ev) => {
    const c = ev.target.closest(".cell");
    if (!c || !c.matches(":focus-visible")) return;
    const e = expertById(Number(c.dataset.id));
    if (!e) return;
    tip.replaceChildren(expertTip(e));
    tip.hidden = false;
    const r = c.getBoundingClientRect();
    placeTip(r.right, r.bottom);
  });
  grid.addEventListener("focusout", () => { tip.hidden = true; });

  // Plan tools. A tool button can disable itself (e.g. "clear"): then park focus on the panel title.
  const tool = (fn) => (ev) => { const b = ev.currentTarget; fn(); if (b.disabled) $("plan-title").focus(); };
  $("pt-copy").onclick = tool(copyMarksToAll);
  $("pt-clear-layer").onclick = tool(clearLayerMarks);
  $("pt-clear-all").onclick = tool(clearAllMarks);
  $("pt-range-layer").onclick = tool(() => applyRange(false));
  $("pt-range-all").onclick = tool(() => applyRange(true));
  $("pt-range").onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); applyRange(!(S.layer && S.layer.n_experts > 0)); }
  };
  $("pt-rand").onclick = tool(randomMarks);
  $("pt-save").onclick = tool(savePlanFile);
  $("pt-load").onclick = () => $("pt-file").click();
  $("pt-file").onchange = () => {
    const f = $("pt-file").files && $("pt-file").files[0];
    $("pt-file").value = "";  // choosing the same file again must fire "change" again
    loadPlanFile(f);
  };
  $("ex-name").oninput = () => { S.nameDirty = $("ex-name").value.trim() !== ""; if (S.model) renderExportGate(planStats()); };
  $("ex-name").onkeydown = (e) => { if (e.key === "Enter" && !e.isComposing && !$("ex-go").disabled) startExport(); };
  $("ex-full").onchange = () => { if (S.model) renderExportGate(planStats()); };
  $("ex-go").onclick = () => startExport();

  // Routing measurement
  $("meas-text").oninput = () => { if (S.model) renderMeasInputs(); };
  $("meas-files-btn").onclick = () => $("meas-files").click();
  $("meas-files").onchange = () => {
    const files = [...($("meas-files").files || [])];
    $("meas-files").value = "";  // choosing the same files again must fire "change" again
    if (files.length) addMeasFiles(files);
  };
  $("meas-go").onclick = () => startMeasure();
  $("meas-cancel").onclick = () => cancelMeasure();
  $("meas-csv").onclick = () => saveMeasCsv();
  for (const m of METRICS) $("mm-" + m).onclick = () => setMeasMetric(m);

  // imatrix import
  $("imx-auto").onclick = () => startImx(true);
  $("imx-go").onclick = () => startImx(false);
  $("imx-src").onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing && !$("imx-go").disabled) { e.preventDefault(); startImx(false); }
  };
  $("imx-cancel").onclick = () => cancelImx();

  // Verification
  for (const id of ["ev-text", "ev-prompts", "ev-max"]) $(id).oninput = () => { if (S.model) renderEvInputs(); };
  for (const id of ["ev-control", "ev-rerun"]) $(id).onchange = () => { if (S.model) renderEvInputs(); };
  $("ev-files-btn").onclick = () => $("ev-files").click();
  $("ev-files").onchange = () => {
    const files = [...($("ev-files").files || [])];
    $("ev-files").value = "";  // choosing the same files again must fire "change" again
    if (files.length) addEvFiles(files);
  };
  $("ev-samples").onclick = () => insertEvSamples();
  $("ev-refresh").onclick = () => { if (S.key) loadEvCands(S.key); };
  $("ev-go").onclick = () => startEval();
  $("ev-cancel").onclick = () => cancelEval();
  $("ev-json").onclick = () => saveEvJson();

  // Pruning curve
  $("cv-load").onclick = () => $("cv-file").click();
  $("cv-file").onchange = () => {
    const f = $("cv-file").files && $("cv-file").files[0];
    $("cv-file").value = "";  // choosing the same file again must fire "change" again
    loadCurveFile(f);
  };
  $("cv-clear").onclick = () => clearCurve();
  $("cv-table-btn").onclick = () => { S.curve.table = !S.curve.table; renderCurve(); };
  for (const id of ["cv-kld", "cv-top1"]) {
    $(id).addEventListener("mousemove", cvHover);
    $(id).addEventListener("mouseleave", () => { tip.hidden = true; });
  }
  const cv = $("meas-canvas");
  cv.addEventListener("mousemove", (ev) => {
    const h = heatHit(ev);
    if (!h) { tip.hidden = true; cv.style.cursor = ""; return; }
    cv.style.cursor = "pointer";
    const rm = S.plan.get(h.layer);
    tip.replaceChildren(el("div", null, el("b", { text: t("heat_tip", { l: h.layer, e: h.e }) }),
      usageLines(h.layer, h.e).map((s) => el("div", { text: s })),
      rm && rm.has(h.e) ? el("div", { class: "tip-rm", text: t("marked") }) : null));
    tip.hidden = false;
    placeTip(ev.clientX, ev.clientY);
  });
  cv.addEventListener("mouseleave", () => { tip.hidden = true; });
  cv.addEventListener("click", (ev) => { const h = heatHit(ev); if (h) selectLayer(h.layer); });
  $("pt-sugg").onclick = tool(applySuggestion);
  $("pt-sugg-k").oninput = () => { if (S.model) renderSuggest(planStats()); };
  $("pt-sugg-k").onkeydown = (e) => { if (e.key === "Enter" && !e.isComposing && !$("pt-sugg").disabled) { e.preventDefault(); applySuggestion(); } };
  $("pt-sugg-metric").onchange = () => setMeasMetric($("pt-sugg-metric").value);
  if (darkQuery && darkQuery.addEventListener) darkQuery.addEventListener("change", () => { if (S.model) { renderMeasResult(); paintHeat(); } });
  if (window.ResizeObserver) {
    let pending = false;
    new ResizeObserver(() => {
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => { pending = false; drawHeat(); });
    }).observe($("meas-heat-wrap"));
  }
}

function hashSource() {
  try { return (new URLSearchParams(location.hash.slice(1)).get("src") || "").trim(); } catch { return ""; }
}

(async function init() {
  wire();
  fillPresets();
  renderStatus();
  renderError();
  renderDetailEmpty();
  refreshEngine();
  // #src= only pre-fills the input. A crafted link must not start a load by itself, so
  // auto-load only a preset id or a key this tab has loaded before (page reload).
  const h = hashSource();
  if (h) $("src").value = h;
  await loadPresets();
  if (h && (presetIds().includes(h) || loadedKeys().includes(h))) startLoad();
})();
