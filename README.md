# moe-workbench

**[Magyar](#magyar) · [English](#english)**

---

## Magyar

Nyílt forráskódú munkapad Mixture-of-Experts (MoE) nyelvi modellek vizsgálatához és karcsúsításához.
A cél: a modell belső szerkezetének megjelenítése, a szakértők használatának mérése a saját
feladatainkon, a felesleges szakértők kézi vagy automatikus törlése, és az eredmény exportálása
GGUF-ként, ami LM Studióban vagy llama.cpp-ben futtatható.

> **Állapot:** korai fejlesztés. Még nincs használható kiadás.

### Tervezett funkciók

- **Szerkezet megjelenítése letöltés nélkül:** Hugging Face-en tárolt safetensors és GGUF modellek
  rétegei, útválasztói és szakértői, részleges (HTTP Range) letöltéssel.
- **Szakértőhasználat mérése:** saját szövegeken vagy beszélgetésnaplókon futtatott mérés,
  rétegenkénti hőtérképpel.
- **Kézi szakértőtörlés:** kattintással megjelölhető és törölhető szakértők, metszési terv mentése.
- **Export:** megmetszett GGUF-fájl írása, kvantált modelleknél is.
- **LM Studio-bekötés:** a megmetszett modell betöltése és összehasonlító mérése.
- **Később:** igény szerinti szakértőletöltés, feladatspecifikus gyógyító tanítás.

Elsődleges célmodell a GLM-5.3 család, a tesztek kisebb MoE-modelleken futnak.

---

## English

An open-source workbench for inspecting and slimming down Mixture-of-Experts (MoE) language models.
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
- **Later:** on-demand expert downloading, task-specific healing fine-tunes.

The primary target is the GLM-5.3 family; tests run on smaller MoE models.

---

## Acknowledgements / Köszönet

This project builds on ideas and methods from:

- [REAP](https://github.com/CerebrasResearch/reap) (Apache-2.0): router-weighted expert activation pruning
- [moecut](https://github.com/lucafulgenzi/moecut) and [moe-scalpel](https://github.com/lucafulgenzi/moe-scalpel) (MIT): GGUF expert profiling and pruning
- [visual-llm](https://github.com/loktar00/visual-llm) (MIT): llama.cpp routing capture and visualization
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT)

## License

MIT, see [LICENSE](LICENSE).
