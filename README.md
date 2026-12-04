# MoE Atlas

*Map every layer, expert and byte of a Mixture-of-Experts model, then cut it down to size.*

An open-source tool for mapping and slimming down Mixture-of-Experts (MoE) language models.
Goal: visualize a model's internal structure, measure expert usage on your own tasks, delete
unneeded experts manually or automatically, and export the result as a GGUF that runs in
LM Studio or llama.cpp.

> **Status:** early development. No usable release yet.

### Planned features

- **Structure view without downloading:** layers, routers and experts of safetensors and GGUF
  models hosted on Hugging Face, using partial (HTTP Range) reads.
- **Expert usage measurement:** run your own texts or chat logs through the model and see
  per-layer heatmaps.
- **Manual expert deletion:** click to mark and delete experts, save a pruning plan.
- **Export:** write a pruned GGUF, including quantized models.
- **LM Studio integration:** load the pruned model and benchmark it against the original.
- **Streamed chat:** fetch selected expert weight ranges and measure router selections during inference.
- **Later:** task-specific healing fine-tunes.

The primary target is the GLM-5.3 family; tests run on smaller MoE models.

### Chat

Start `python server.py`, open `http://127.0.0.1:8765/chat.html` (or the "Chat with a model"
link on the main page), load a local GGUF (the original or a pruned export) and talk to it.
Two models can be loaded side by side to compare their answers. The chat runs LM Studio's
llama-server on the CPU; a model is unloaded after 15 minutes without use, and a measurement
or verification unloads the chat models first. Conversations stay in the browser.

### Streamed GGUF chat

Open **Streamed chat** from the chat page to run a Hugging Face GGUF through the Linux or WSL
CPU runner. The default source is the GLM-5.3 UD-IQ1_S variant. Setup and the pinned compute
runtime are described in [Native stream runner](moeatlas/native/README.md).

On Ubuntu, the file projection requires `fuse` and `python3-fusepy`. Set
`MOEATLAS_STREAM_RUNTIME` to the built executable if it lives outside
`~/.cache/moeatlas/stream-runtime/build/moeatlas-stream-chat`. In a WSL distro without `/etc/mtab`,
start Atlas from the repository with `unshare -Ur -m -- python3 server.py --port 18765`.
Then open `http://127.0.0.1:18765/stream-chat.html`.

The loader pins the repository revision and exposes read-only virtual files over HTTP Range.
It fetches weight blocks on access and applies a per-request download limit. The chat shows
the router's selections as the input is processed and summarizes the decoded reply on completion.
Cold GLM-5.3 requests can still transfer many gigabytes and take a long time. Each send replays
the conversation.

Streamed chat saves conversations and expert reports in the local SQLite database at
`~/.local/share/moeatlas/streamed-chats.sqlite3` on Linux or WSL. Set `MOEATLAS_CHAT_DB`
to choose a different database path. Open **Saved chats** to continue a conversation after a
browser or server restart. **New chat** starts another conversation and keeps earlier chats.

---

## Acknowledgements

This project builds on ideas and methods from:

- [REAP](https://github.com/CerebrasResearch/reap) (Apache-2.0): router-weighted expert activation pruning
- [moecut](https://github.com/lucafulgenzi/moecut) and [moe-scalpel](https://github.com/lucafulgenzi/moe-scalpel) (MIT): GGUF expert profiling and pruning
- [visual-llm](https://github.com/loktar00/visual-llm) (MIT): llama.cpp routing capture and visualization
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)

## License

MIT, see [LICENSE](LICENSE).
