# fast-dlms

Proxy-guided diffusion language generation on Apple Silicon. Explore with
**EB, Top-k-C, BD and DUS**, select a live candidate using normalized proxies,
and continue with model-specific caching and self-speculation.

Supports **Dream-Coder-7B, Nemotron-Labs-Diffusion-8B and LLaDA-8B-Instruct** at
**Q4/Q6/Q8**. One input at a time; all candidate work counts in generation time.

![Dream Q4 generating Python binary search through the fast-dlms CLI](docs/assets/demo.gif)

*Real streamed CLI output. Loading shortened; timing is for this prompt. [Capture details](docs/assets/demo.json).*

## Quick start

Requires macOS on Apple Silicon, Python 3.11+, and `curl`. Tested on a 24 GiB Mac.
Original checkpoint downloads are about 14–16 GiB per model.

```sh
git clone https://github.com/devichand579/fast-dlms.git
cd fast-dlms
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
fastdlms pull dream
fastdlms run dream "Explain binary search." --bits 4 -n 256
```

| CLI name | Checkpoint |
|---|---|
| `dream` | [Dream-Coder-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-Coder-v0-Instruct-7B) |
| `nemotron` | [Nemotron-Labs-Diffusion-8B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) |
| `llada` | [LLaDA-8B-Instruct](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct) |

`pull` verifies pinned file hashes and resumes partial downloads. Checkpoints
live under `~/.fastdlms/models/`; use `--model-dir` or `FASTDLMS_MODELS_DIR` to
change locations. Checkpoint Python code is never executed. [Model details](docs/models.md).

`run` streams the selected candidate's stable text by default. Use `--no-stream`
for buffered output, `--json` for one final JSON document, or `--verbose` for
decoder diagnostics. It accepts a prompt or stdin, `--bits 4|6|8`, `-n` for the
output cap, repeatable `--stop`, and `--memory-report`. Nemotron needs at least
32 output tokens. The sampled process-memory guard defaults to **16 GiB**;
`--memory-gib` lowers it. Only one CLI job runs at once. [Method](docs/method.md).

## Results

Dream Q4/cap256 averaged **42.19 actual tok/s** across three passes, with
**19/25 HumanEval and 19/25 GSM8K** correct and a mean output of **136.42 tokens**.
The full study covered three models × three precisions × caps 128/256/512 on
25 fixed problems per task. GSM8K uses flexible numeric extraction. These are
pre-cleanup subset measurements; saved-answer parity was checked after cleanup.

[Full report](results/study-2026-12-18/report.md) ·
[CSV](results/study-2026-12-18/summary.csv) ·
[Chart](results/study-2026-12-18/quality-speed.png)

## Development

```sh
python -m pip install -e '.[test]'
make test          # tiny inputs; 2 GiB parent guard
make integration   # one saved answer/model; local weights, serial 16 GiB guard
```

Runtime code is in `src/fastdlms/{method,models}` with `cli.py`, `runtime.py` and
`memory.py`. [Cleanup notes](docs/cleanup.md). Code is MIT licensed; model weights
retain their upstream licenses. Third-party notices are in `licenses/`.
