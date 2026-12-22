# Do independent answers help Qwen4?

**One audit prompt was sufficient on this set at 1024 tokens.** It solved all 24 cases in 405 seconds. Two solutions with conditional review also solved 24, taking 753 seconds in serial. The direct prompt alone solved 23 in 333 seconds. A one-case difference does not establish a general advantage.

| Total tokens allowed per proposal | Method | Exact | Calls | Completion tokens | Active time |
|---:|---|---:|---:|---:|---:|
| 1024 | A, direct | 23/24 | 24 | 7,013 | 332.9 s |
| 1024 | B, audit | 24/24 | 24 | 8,585 | 405.0 s |
| 1024 | A + B with conditional review | 24/24 | 49 | 15,897 | 752.6 s |
| 256 | A, direct | 11/24 | 24 | 4,173 | 206.4 s |
| 256 | B, audit | 11/24 | 24 | 4,424 | 216.3 s |
| 256 | A + B with conditional review | 13/24 | 61 | 14,520 | 703.1 s |

[Full-budget trace](paired-1024.csv) · [Short-budget trace](paired-256.csv)

At 1024 tokens, A and B agreed on 23 answers. All 23 were correct. On the remaining payment problem A counted both T7 and T07 as repeated settlements. Only T07 was actually settled twice. B and the reviewer both got this right.

At 256 tokens, the two solvers gave the same wrong answer twice. Review was triggered on 13 cases and confirmed a proposal in four. On nine, the reviewer returned a third answer. Only 13 cases had a correct proposal to choose from in the first place. Selection reached that ceiling.

**Exploratory result.** Accepting the reviewer's valid new answer instead of falling back on unresolved cases would have yielded 21/24 with the same calls. The reviewer solved eight of the nine unresolved cases. For example, on the first interval problem the two proposals gave 261 and 297 minutes. The reviewer recomputed the correct 260. This scoring variant was introduced after observing disagreements and needs a new test set. It still cost more than a single 1024-token request per task in this run.

The individual A and B rows reuse their respective calls from the paired runs. The comparison isolates the incremental value of review. It does not measure a weight update, parallel execution speed or a change in general intelligence.

## What ran

One frozen Qwen4 checkpoint received two separate prompts per case. A and B received the same user message, JSON Schema, temperature, seed and token budget. Neither saw the other's answer. Execution order alternated within each task family. The roles describe instructions, not two statistically independent models.

* **A** solves the problem directly.
* **B** starts from the requested fields, checks relevant items against the source and reconciles totals.
* **C** runs only when A and B fail to agree on a valid object. It sees the question and the well-formed proposals in a reproducible order determined by a hash of the question. It does not see who generated them. It must return a complete answer.

The comparator rejects missing or extra keys, duplicate keys, type substitutions, trailing text and incomplete responses. Object key order and whitespace do not matter. Arrays declared as sets are sorted and cannot contain duplicates. All other arrays preserve order. If C matches a proposal, the system selects that proposal. If it matches neither, the result is marked unresolved. We score the first valid proposal as the fallback, preferring A. An empty fallback is a miss. An answer key is used only after these decisions.

The 24 tasks are four variants in each of six families covering inventory, interval overlap, access logs, signed revisions, task dependencies and payments. The generator and keys were frozen before the first run. The same 24 prompts were reused with shorter budgets as a follow-up after observing frequent agreement. Do not count the two runs as 48 distinct problems. The suite is small and synthetic. A single correct answer can change the score by 4.2 percentage points.

## Reproduce

Use the [pinned model](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF/tree/81a0b3d826fcfb27cdc3a04ee91df94218a451d7) and [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977). The measured server used Windows x64, Vulkan, one slot with 4096 tokens and 21 layers on the GPU. No adapter was loaded. The HTTP client used streaming with usage reporting and disabled prompt caching. Only the final content and aggregate usage are recorded. Temperature was 0, seed 42, reasoning effort low. The 1024-token profile allocated up to 640 tokens to reasoning and the 256-token profile up to 160. C always had 1024 tokens in total. The JSON Schema, exact instructions and comparison rules are in [independent.py](../src/independent.py).

From the repository root, recompute both scores without a model using Python 3.12. Choose an empty output directory. CSV rows can span multiple lines because final responses may contain line breaks.

```sh
python experiments/paired_cases.py results/paired
python paired.py score results/paired/questions.json measurements/paired-1024.csv --keys results/paired/keys.json
python paired.py score results/paired/questions.json measurements/paired-256.csv --keys results/paired/keys.json --proposal-limit 256
python -m unittest discover -s tests
```

To collect new responses, start the local server from the model directory.

```sh
llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --alias qwen4 --host 127.0.0.1 --port 8080 --no-webui --device Vulkan0 -ngl 21 -np 1 -c 4096 -t 6 -tb 6 -b 512 -ub 256 --load-mode mmap --lazy-mode on --fit off -ot per_layer_token_embd=CPU --no-context-shift --cache-ram 0 --ctx-checkpoints 0 --reasoning auto --reasoning-format deepseek --no-warmup --spec-type none
```

In another terminal, from the repository root, run the following commands. Only the questions file is required for generation. Use the resulting CSV files instead of the published traces in the scoring commands above.

```sh
python paired.py run results/paired/questions.json results/paired/full.csv
python paired.py run results/paired/questions.json results/paired/short.csv --proposal-limit 256
```

The [scorer](../paired.py) replays the review decision and checks the batch digest, logical request digests, role coverage, finish flags and usage limits before grading. The request digest covers the model-facing request without transport options. It does not authenticate the response. The two CSVs contain the final model outputs for the synthetic questions, including errors.

Times are serial sums for completed attempts. The original measurements used a low-priority process that could yield to other workloads. Explicit pauses, waiting between requests, startup and discarded interruptions are excluded. The standalone runner runs uninterrupted. These figures are most useful for comparing compute costs within the same run. They do not predict end-to-end response latency under load.

The 1024-token run recorded 23 interrupted attempts before switching to pausing and resuming the test process. Partial generations were discarded. The interruptions took 156.7 seconds, and completed requests spent 412.2 seconds paused. The 256-token run spent 328.4 seconds paused. Neither run had a scored completion cut off at the total token limit. Both traces contain only completed attempts.
