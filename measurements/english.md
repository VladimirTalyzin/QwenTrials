# Qwen4 English JSON trial

**The largest observed gain came from enabling low reasoning.** Both low-reasoning profiles passed all 12 cases in this run. The rank-64 adapter added no exact matches to the bounded profile. With reasoning disabled, it lost one exact match on the merge case.

| Profile | Exact | Median time | Total completion tokens | Longest completion |
|---|---:|---:|---:|---:|
| Direct | 6/12 | 1.766 s | 457 | 185 |
| Bounded | 12/12 | 5.875 s | 994 | 124 |
| Extended | 12/12 | 4.969 s | 983 | 124 |
| Direct with adapter | 5/12 | 1.828 s | 367 | 127 |
| Bounded with adapter | 12/12 | 4.735 s | 1,033 | 178 |

The direct and bounded profiles both allow 256 completion tokens in total. The bounded profile limits reasoning to 160 of those tokens. The extended profile allows up to 2,048 tokens. Neither unpatched low-reasoning run reached 160 total tokens on any of these examples. This suite therefore gives little evidence about behavior when the reasoning cap is reached.

The 12 English cases cover accounting, time intervals, revisions, identifiers, data types, sets and ordering. The runner scored one answer per case and profile. It sent only the system and user messages and checked strict JSON locally. The score includes both correct reasoning and compliance with the output format. A single run on a small synthetic set does not establish a general accuracy or speed advantage.

## Reproduction

- [Pinned GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/tree/81a0b3d826fcfb27cdc3a04ee91df94218a451d7) and [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)
- [Runner and fixtures](../evaluate.py) at commit `e04e9cecf3f724d6ca53b4659bfce5d64e4fa1dd`
- [Per-request measurements](qwen4-english.csv) with 60 independently rechecked request digests
- Windows x64, Vulkan, 19 GPU layers, two slots, 65,536 tokens per slot. Requests ran one at a time with an adapter loaded and an explicit per-request scale. Scale 0 disabled the correction and scale 1 enabled it.
- Timings measure elapsed request time. They include prefill, generation and local overhead. They can vary with hardware, caching and background load. The profile order rotates between cases.

Example server command for the same inference settings, assuming sufficient memory and the adapter file in the current folder.

```sh
llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --alias qwen4 --host 127.0.0.1 --port 8080 --device Vulkan0 -ngl 19 -c 131072 -np 2 -t 8 -tb 8 -b 1024 -ub 256 --load-mode mmap --lazy-mode on --fit off -ot per_layer_token_embd=CPU --no-context-shift --cache-ram 0 --ctx-checkpoints 0 --reasoning auto --reasoning-format deepseek --no-warmup --spec-type none --lora q4-k64.gguf
python evaluate.py --adapter --output trial.jsonl
```

## Adapter provenance

The [builder](../experiments/recover.py) corrects the key projection at layers 3, 7, 11, 15, 19, 23, 27, 31, 35 and 39. Rank 64 gives 20 FP16 tensors. The adapter is 3,278,400 bytes. Its SHA-256 for this run is `95eb430c30f1aa351a7fc7d138f2f76f57f89d90bd0c5935936628eaeb391d5f`. SVD implementations can produce different factors. The archive is an experimental reproduction asset. The results above do not support enabling it by default.
