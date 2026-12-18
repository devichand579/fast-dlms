# Checkpoints

`fastdlms pull MODEL` downloads only configuration, tokenizer and safetensors
files from the pinned revision below. It validates Hub Git-blob SHA1 or LFS
SHA256 identities before marking `download-manifest.json` verified. Partial
files use `.part`; existing complete files are content-checked before reuse.
No checkpoint Python files are downloaded or executed.

| Model | Revision | Default directory |
|---|---|---|
| Dream-Coder-7B | `5d9e88c723af9045f362748b5284bdf43d9c501e` | `~/.fastdlms/models/dream-coder` |
| Nemotron-Labs-Diffusion-8B | `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc` | `~/.fastdlms/models/nld-8b` |
| LLaDA-8B-Instruct | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | `~/.fastdlms/models/llada-8b-instruct` |

Use `--model-dir PATH` with both `pull` and `run` for a custom destination, or
set `FASTDLMS_MODELS_DIR` to a parent directory. `fastdlms models` reports default
locations. Weight quantization happens during loading; Q4/Q6/Q8 use the same
original downloaded checkpoint with group size 32.

Supported checkpoint architectures and tokenizers are intentionally pinned.
Dream uses its native tokenizer regex and chat template. LLaDA uses native
same-position predictions and special-token IDs. Nemotron uses its native
bidirectional drafts with causal verification and tokenizer template.

Model terms are provided by their upstream repositories:
[Dream](https://huggingface.co/Dream-org/Dream-Coder-v0-Instruct-7B),
[Nemotron](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B), and
[LLaDA](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct).
