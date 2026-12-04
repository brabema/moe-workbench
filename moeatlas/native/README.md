# Native demand-paged chat runner

Build inside Linux or WSL2. The runner uses llama.cpp for the forward pass and opens the demand-paged GGUF paths supplied by MoE Atlas. It also accepts a local GGUF for a smoke test.

```bash
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git /path/to/llama.cpp
git -C /path/to/llama.cpp checkout 59b716523f1ba73be12a9f0f51eb4c072b7fa523
cmake -S moeatlas/native -B /path/to/build -G Ninja \
  -DLLAMA_SOURCE_DIR=/path/to/llama.cpp -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/build --target moeatlas-stream-chat -j 3
```

The build disables mmap prefetch and sequential read-ahead without modifying the llama.cpp checkout. The runner uses the CPU and keeps the model's file-backed weights in their original GGUF layout. It uses no warm-up decode or tensor repacking.

The only argument is the absolute GGUF path. For a split model, use the first shard. Send one UTF-8 JSON request on standard input and close stdin. The request contains `messages` and can include `n_ctx`, `threads`, `max_tokens`, `temperature`, `top_p` and `reasoning`.

```bash
printf '%s\n' '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":4}' \
  | /path/to/build/moeatlas-stream-chat /path/to/model-00001-of-00006.gguf
```

Standard output carries `route` events for cumulative prompt expert counts and `delta` events for reply text, followed by `done` or `error`, one JSON object per line. `route.layer` and `done.layers` use zero-based layer IDs. Each layer's `experts` counts come from the prompt prefill. `generated_experts` counts come from reply tokens decoded to produce subsequent tokens. `routed_completion_tokens` reports how many response tokens were decoded. Upstream diagnostics go to standard error.
