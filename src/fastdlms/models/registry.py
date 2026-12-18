"""Pinned model identities and portable local checkpoint locations."""
from dataclasses import dataclass
from pathlib import Path
import json
import os


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repository: str
    revision: str
    directory: str

    def path(self):
        base = Path(os.environ.get("FASTDLMS_MODELS_DIR", Path.home() / ".fastdlms/models"))
        return base.expanduser() / self.directory


MODELS = {
    "dream": ModelSpec("dream", "Dream-org/Dream-Coder-v0-Instruct-7B",
                       "5d9e88c723af9045f362748b5284bdf43d9c501e", "dream-coder"),
    "nemotron": ModelSpec("nemotron", "nvidia/Nemotron-Labs-Diffusion-8B",
                          "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc", "nld-8b"),
    "llada": ModelSpec("llada", "GSAI-ML/LLaDA-8B-Instruct",
                       "08b83a6feb34df1a6011b80c3c00c7563e963b07", "llada-8b-instruct"),
}


def checkpoint_path(family, override=None):
    spec = MODELS[family]
    path = Path(override).expanduser().resolve() if override else spec.path().resolve()
    manifest_path = path / "download-manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Verified checkpoint not found at {path}; specify --model-dir.")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("repo"), manifest.get("revision"), manifest.get("status")) != (
            spec.repository, spec.revision, "verified"):
        raise ValueError(f"Checkpoint must be the verified pinned revision of {spec.repository}.")
    return path
