# Proxy-guided decoding: task evaluation

Hardware: Apple M5 Pro, 24 GiB unified memory, macOS 26.5.1.

One unique input at a time; internal candidates belong to that input. Sampled memory guard: 16 GiB.
HumanEval and GSM8K use the same frozen 25 problems per task in every cell; zero-shot lm-eval 0.4.12.
All candidate/discard work, tokenization, task-stop checks and final decoding count in latency.
Model loading/warmup and later grading are separate. These are subset results, with one generation per problem.

Dream uses the archived cached/router/greedy-continuation configuration. Nemotron uses its archived stochastic verified-prefix search plus native self-speculation. LLaDA is a separately validated port of Dream decoder settings, not a historical LLaDA speed result.

| Model | Bits | Cap | Task | Answers | Mean length | Actual tok/s | Correct | Budget stop |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| dream | 4 | 128 | humaneval_instruct | 25 | 101.36 | 41.80 | 15/25 | 11/25 |
| dream | 4 | 128 | gsm8k | 25 | 125.80 | 43.20 | 4/25 | 22/25 |
| dream | 4 | 256 | humaneval_instruct | 25 | 86.44 | 35.58 | 19/25 | 0/25 |
| dream | 4 | 256 | gsm8k | 25 | 186.40 | 43.62 | 19/25 | 2/25 |
| dream | 4 | 512 | humaneval_instruct | 25 | 111.36 | 31.68 | 20/25 | 0/25 |
| dream | 4 | 512 | gsm8k | 25 | 185.80 | 38.19 | 21/25 | 0/25 |
| dream | 6 | 128 | humaneval_instruct | 25 | 97.68 | 34.66 | 18/25 | 11/25 |
| dream | 6 | 128 | gsm8k | 25 | 124.56 | 38.35 | 4/25 | 22/25 |
| dream | 6 | 256 | humaneval_instruct | 25 | 91.64 | 30.69 | 19/25 | 0/25 |
| dream | 6 | 256 | gsm8k | 25 | 179.92 | 37.21 | 19/25 | 1/25 |
| dream | 6 | 512 | humaneval_instruct | 25 | 79.24 | 26.48 | 18/25 | 0/25 |
| dream | 6 | 512 | gsm8k | 25 | 182.60 | 34.43 | 20/25 | 0/25 |
| dream | 8 | 128 | humaneval_instruct | 25 | 96.32 | 33.45 | 18/25 | 10/25 |
| dream | 8 | 128 | gsm8k | 25 | 125.52 | 36.80 | 6/25 | 22/25 |
| dream | 8 | 256 | humaneval_instruct | 25 | 94.44 | 30.20 | 19/25 | 0/25 |
| dream | 8 | 256 | gsm8k | 25 | 187.76 | 37.30 | 19/25 | 3/25 |
| dream | 8 | 512 | humaneval_instruct | 25 | 82.84 | 27.09 | 19/25 | 0/25 |
| dream | 8 | 512 | gsm8k | 25 | 178.80 | 32.95 | 17/25 | 0/25 |
| nemotron | 4 | 128 | humaneval_instruct | 25 | 107.16 | 20.27 | 20/25 | 14/25 |
| nemotron | 4 | 128 | gsm8k | 25 | 120.04 | 23.68 | 8/25 | 19/25 |
| nemotron | 4 | 256 | humaneval_instruct | 25 | 151.36 | 24.91 | 21/25 | 3/25 |
| nemotron | 4 | 256 | gsm8k | 25 | 177.00 | 30.58 | 21/25 | 5/25 |
| nemotron | 4 | 512 | humaneval_instruct | 25 | 164.28 | 25.73 | 21/25 | 0/25 |
| nemotron | 4 | 512 | gsm8k | 25 | 185.60 | 31.58 | 23/25 | 0/25 |
| nemotron | 6 | 128 | humaneval_instruct | 25 | 87.72 | 14.55 | 16/25 | 8/25 |
| nemotron | 6 | 128 | gsm8k | 25 | 123.08 | 19.65 | 4/25 | 20/25 |
| nemotron | 6 | 256 | humaneval_instruct | 25 | 105.20 | 16.54 | 20/25 | 2/25 |
| nemotron | 6 | 256 | gsm8k | 25 | 212.64 | 29.01 | 11/25 | 12/25 |
| nemotron | 6 | 512 | humaneval_instruct | 25 | 111.32 | 16.97 | 20/25 | 0/25 |
| nemotron | 6 | 512 | gsm8k | 25 | 255.48 | 32.57 | 16/25 | 1/25 |
| nemotron | 8 | 128 | humaneval_instruct | 25 | 94.08 | 13.13 | 15/25 | 11/25 |
| nemotron | 8 | 128 | gsm8k | 25 | 122.24 | 17.03 | 4/25 | 20/25 |
| nemotron | 8 | 256 | humaneval_instruct | 25 | 126.60 | 16.37 | 20/25 | 2/25 |
| nemotron | 8 | 256 | gsm8k | 25 | 204.08 | 24.82 | 12/25 | 11/25 |
| nemotron | 8 | 512 | humaneval_instruct | 25 | 136.00 | 16.86 | 20/25 | 0/25 |
| nemotron | 8 | 512 | gsm8k | 25 | 226.64 | 26.59 | 17/25 | 0/25 |
| llada | 4 | 128 | humaneval_instruct | 25 | 90.16 | 31.18 | 10/25 | 0/25 |
| llada | 4 | 128 | gsm8k | 25 | 112.84 | 42.52 | 16/25 | 0/25 |
| llada | 4 | 256 | humaneval_instruct | 25 | 146.52 | 31.85 | 9/25 | 0/25 |
| llada | 4 | 256 | gsm8k | 25 | 228.96 | 47.80 | 19/25 | 0/25 |
| llada | 4 | 512 | humaneval_instruct | 25 | 195.24 | 30.39 | 10/25 | 0/25 |
| llada | 4 | 512 | gsm8k | 25 | 273.40 | 41.70 | 17/25 | 0/25 |
| llada | 6 | 128 | humaneval_instruct | 25 | 100.16 | 26.63 | 9/25 | 0/25 |
| llada | 6 | 128 | gsm8k | 25 | 107.08 | 36.47 | 17/25 | 0/25 |
| llada | 6 | 256 | humaneval_instruct | 25 | 120.80 | 24.22 | 9/25 | 0/25 |
| llada | 6 | 256 | gsm8k | 25 | 225.64 | 42.78 | 16/25 | 0/25 |
| llada | 6 | 512 | humaneval_instruct | 25 | 151.36 | 23.28 | 11/25 | 0/25 |
| llada | 6 | 512 | gsm8k | 25 | 248.00 | 36.43 | 21/25 | 0/25 |
| llada | 8 | 128 | humaneval_instruct | 25 | 99.12 | 25.61 | 9/25 | 0/25 |
| llada | 8 | 128 | gsm8k | 25 | 109.28 | 35.25 | 19/25 | 0/25 |
| llada | 8 | 256 | humaneval_instruct | 25 | 116.60 | 23.26 | 9/25 | 0/25 |
| llada | 8 | 256 | gsm8k | 25 | 226.96 | 40.78 | 16/25 | 0/25 |
| llada | 8 | 512 | humaneval_instruct | 25 | 167.08 | 23.55 | 12/25 | 0/25 |
| llada | 8 | 512 | gsm8k | 25 | 262.76 | 35.17 | 21/25 | 0/25 |

## Pooled operating points across the two fixed task subsets

Pooled speed is total actual tokens divided by total generation time across all 50 problems. Correct/50 adds the two task counts; per-task scores above remain the benchmark metrics.

| Model | Bits | Cap | Actual tok/s | Correct / 50 | Mean length |
|---|---:|---:|---:|---:|---:|
| dream | 4 | 128 | 42.56 | 19 | 113.58 |
| dream | 4 | 256 | 40.71 | 38 | 136.42 |
| dream | 4 | 512 | 35.46 | 41 | 148.58 |
| dream | 6 | 128 | 36.63 | 22 | 111.12 |
| dream | 6 | 256 | 34.72 | 38 | 135.78 |
| dream | 6 | 512 | 31.56 | 38 | 130.92 |
| dream | 8 | 128 | 35.26 | 24 | 110.92 |
| dream | 8 | 256 | 34.58 | 38 | 141.10 |
| dream | 8 | 512 | 30.83 | 36 | 130.82 |
| nemotron | 4 | 128 | 21.94 | 28 | 113.60 |
| nemotron | 4 | 256 | 27.68 | 42 | 164.18 |
| nemotron | 4 | 512 | 28.54 | 44 | 174.94 |
| nemotron | 6 | 128 | 17.15 | 20 | 105.40 |
| nemotron | 6 | 256 | 23.22 | 31 | 158.92 |
| nemotron | 6 | 512 | 25.46 | 36 | 183.40 |
| nemotron | 8 | 128 | 15.08 | 19 | 108.16 |
| nemotron | 8 | 256 | 20.73 | 32 | 165.34 |
| nemotron | 8 | 512 | 21.86 | 37 | 181.32 |
| llada | 4 | 128 | 36.61 | 26 | 101.50 |
| llada | 4 | 256 | 39.99 | 28 | 187.74 |
| llada | 4 | 512 | 36.10 | 27 | 234.32 |
| llada | 6 | 128 | 30.95 | 26 | 103.62 |
| llada | 6 | 256 | 33.76 | 25 | 173.22 |
| llada | 6 | 512 | 30.00 | 32 | 199.68 |
| llada | 8 | 128 | 29.90 | 28 | 104.20 |
| llada | 8 | 256 | 32.48 | 25 | 171.78 |
| llada | 8 | 512 | 29.51 | 33 | 214.92 |

Highest observed correct count among completed points above 40 pooled tok/s: dream Q4 / cap256, 40.71 tok/s, 38/50 correct. This is a descriptive choice from this fixed subset, not a generalization or baseline-relative claim.

## Dream Q4 / cap256 timing confirmation

The narrow initial margin above 40 tok/s was checked using two predeclared fresh passes of the same 50 problems and identical decoder settings. Every timing is retained. These repeat runs do not increase the number of unique evaluation problems.

| Pass | Actual tok/s | HumanEval / 25 | GSM8K / 25 | Mean length | Texts matching initial / 50 |
|---|---:|---:|---:|---:|---:|
| 1 | 40.71 | 19 | 19 | 136.42 | 50 |
| 2 | 43.68 | 19 | 19 | 136.42 | 50 |
| 3 | 42.27 | 19 | 19 | 136.42 | 50 |

Pooled across all 3 available passes: **42.19 actual tok/s** (total visible tokens / total generation seconds). Status: complete. All passes were independently scored; quality denominators remain 25 per task per pass.

Complete cells: 27/27. A cell contains 25 HumanEval plus 25 GSM8K answers.

GSM8K quality in the table uses the frozen flexible final-number extraction; strict #### formatting scores are also saved in summary.json. Budget stop means reaching the generation cap without a task stop or native EOS. Raw cap-reached, invalid-canvas, numeric-parse and process-memory diagnostics remain in CSV/JSON. Process memory peaks include loading, warmup and reference gates, not just one cell. No answer repairs. No baseline-relative speedup or quality-preservation claim.

Incomplete and unrun cells are listed in summary.json; they are not assigned estimated scores. Published tables retain complete task-level metrics and timing confirmations. Full raw response traces, scoring logs and run-specific source snapshots are retained in the local research archive; they are not included in this source repository.

## Interpreting the operating points

Early exploration has a fixed cost for each input. Nemotron evaluates up to eight 32-token verified prefixes before selecting one; only the selected final answer contributes to returned token throughput. This cost is less amortized on short answers. Dream and the LLaDA port prune candidates after 4 and 17 logical steps and reuse certified duplicate body work.

A larger max_tokens value is an upper bound, not a forced answer length. For Dream/LLaDA it also enlarges the masked context up to the fixed 512-token lookahead. Per-step work and the sampled trajectory can therefore change even when the returned answer remains short. Scores characterize these fixed task subsets and declared configurations; proxy confidence and model self-verification do not certify factual or functional correctness.
