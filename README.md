# QwenTrials

Small, reproducible experiments with Qwen4 generation settings and attention weights. The first question is practical. Can a short reasoning budget help Qwen4 produce correct JSON while keeping the entire completion within 256 tokens?

## Independent answers and conditional review

[Paired experiment and reproduction commands](measurements/paired.md) · [1024-token responses](measurements/paired-1024.csv) · [256-token responses](measurements/paired-256.csv)

On 24 synthetic English problems with JSON Schema, a single audit prompt and a pair of solvers with conditional review each achieved 24/24 at 1024 tokens. The audit prompt used 46% less active time. With 256 tokens per solver, the paired method selected 13 correct answers. Two short attempts sometimes agreed on the same error. The scorer reconstructs each decision before applying the answer key. Both individual prompts are also scored separately to measure the value of review. You can replay the published traces without a model.

## First measurements

On the [12-case English suite](measurements/english.md), low reasoning improved exact JSON matches from 6/12 to 12/12 at the same 256-token limit. Median request time increased from 1.77 to 5.88 seconds. Adding the experimental adapter to the bounded profile left the score at 12/12. Run the suite on your own hardware before choosing a profile.

[Experimental adapter and model license](https://github.com/VladimirTalyzin/QwenTrials/releases/tag/v0.1.0) | [Raw measurements](measurements/qwen4-english.csv)

## Quick start

Use Python 3.12 and a local [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) server with the [Q4_K_M release](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/tree/81a0b3d826fcfb27cdc3a04ee91df94218a451d7). The tests do not require a model.

```sh
python -m unittest discover -s tests
python src/qwen4_profile.py
```

Start the server in a separate terminal. Adjust GPU placement for your hardware.

```sh
llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --alias qwen4 --reasoning auto --reasoning-format deepseek --host 127.0.0.1 --port 8080 -np 1 -c 4096
```

Run the English suite from the repository root.

```sh
python evaluate.py --output trial.jsonl
```

The runner sends 12 synthetic prompts under each profile, rotates the order across prompts and saves one record per trial. Each row contains an exact-match flag, elapsed time, completion length, finish reason and request digest. It does not record model reasoning or send the answer key. Choose a new output file for each run.

## Profiles

| Name | Reasoning effort | Reasoning budget | Total completion cap |
|---|---|---:|---:|
| direct | off | 0 | 256 |
| bounded | low | 160 | 256 |
| extended | low | Server default | 2048 |

The bounded profile uses llama.cpp's `reasoning_budget_tokens` and an empty budget message. The cap includes reasoning and the final answer. Check that the selected backend actually enforces the budget. The extended profile changes both the reasoning mode and total allowance compared with direct. All profiles use temperature 0, seed 42, nonstreaming responses and disabled prompt caching. For an existing client, import `qwen4_request` and `final_text` from [the profile module](src/qwen4_profile.py).

The scorer rejects duplicate keys, type substitutions, extra text and incomplete responses. Object key order and insignificant whitespace are ignored. This is a small diagnostic suite. It cannot establish general model quality.

## Experimental weight correction

The optional adapter approximates the residual between the original BF16 and quantized key projections in all ten full-attention layers. Each projection uses a rank-64 truncated SVD with FP16 factors. No prompts or labels enter the factorization. Smaller matrix error does not guarantee better answers.

The builder targets Windows x64, NumPy and the b12977 GGML library. Run it in a separate working directory containing the pinned GGUF and the matching `runtime/ggml-base.dll` with its dependencies. Use only a trusted local build.

```sh
python path/to/experiments/fetch_keys.py
python path/to/experiments/recover.py
```

The first command downloads byte ranges from the [pinned BF16 checkpoint](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/tree/0b86787a3396095bc19ab2746ac58040ee53cc01). The second verifies the entire base GGUF, checks tensor descriptors and writes `q4-k64.gguf` and `k64.json`. Base SHA-256 is `15de1f950864ffa55ab2dcfe1da06addb69cff87e83538afed2165024d329e05`. The output is specific to this quantization. Do not merge it into the original checkpoint.

Load the adapter with `--lora q4-k64.gguf --lora-init-without-apply` and use `python evaluate.py --adapter --output paired.jsonl`. This adds two profiles with scale 1. Controls explicitly set scale 0. Check adapter activation using next-token log probabilities before interpreting small differences.

Model weights and compiled binaries are distributed separately by their respective authors. See the [model license](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/blob/main/LICENSE). For related work on activation-aware error reconstruction, see [Zhang et al., ICML 2024](https://proceedings.mlr.press/v235/zhang24j.html). This experiment uses unweighted SVD.
