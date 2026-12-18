"""Stream and content-verify pinned checkpoint files without loading model weights."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote

from .registry import MODELS


def metadata_for(spec):
    url = f"https://huggingface.co/api/models/{spec.repository}/revision/{spec.revision}?blobs=true"
    response = subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "20",
        "--max-time", "60", "--max-filesize", str(8 * 1024**2), url], check=True, capture_output=True)
    raw = response.stdout
    if len(raw) > 8 * 1024**2:
        raise ValueError("Checkpoint metadata exceeds the expected size.")
    metadata = json.loads(raw)
    if (metadata.get("id"), metadata.get("sha")) != (spec.repository, spec.revision):
        raise ValueError("Hub metadata does not match the pinned model revision.")
    return metadata, hashlib.sha256(raw).hexdigest()


def selected_files(family, metadata):
    names = {"config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
             "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja",
             "generation_config.json", "model.safetensors.index.json", "LICENSE", "LICENSE.txt"}
    entries = [entry for entry in metadata["siblings"]
               if entry["rfilename"] in names or re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", entry["rfilename"])]
    for entry in entries:
        name = entry["rfilename"]
        if name in (".", "..") or not re.fullmatch(r"[\w.-]+", name) or not isinstance(entry.get("size"), int) or entry["size"] < 0:
            raise ValueError("Invalid checkpoint filename or size.")
        digest = entry.get("lfs", {}).get("sha256") or entry.get("blobId", "")
        if not re.fullmatch(r"[0-9a-f]{64}" if entry.get("lfs") else r"[0-9a-f]{40}", digest):
            raise ValueError("Missing checkpoint content identity.")
    required = {"config.json", "tokenizer_config.json"}
    required |= ({"vocab.json", "merges.txt", "added_tokens.json", "model.safetensors.index.json"} if family == "dream"
                 else {"tokenizer.json", "model.safetensors.index.json"} if family == "llada"
                 else {"tokenizer.json", "chat_template.jinja", "model.safetensors"})
    if not required <= {entry["rfilename"] for entry in entries} or not any(entry["rfilename"].endswith(".safetensors") for entry in entries):
        raise ValueError("Pinned checkpoint is missing required files.")
    return sorted(entries, key=lambda entry: (bool(entry.get("lfs")), entry["rfilename"]))


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return None
    sha = hashlib.sha256()
    blob = hashlib.sha1(("blob " + str(entry["size"]) + "\0").encode())
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024**2):
            sha.update(chunk)
            blob.update(chunk)
    matches = sha.hexdigest() == entry["lfs"]["sha256"] if entry.get("lfs") else blob.hexdigest() == entry["blobId"]
    return sha.hexdigest() if matches else None


def fetch_file(url, path):
    from ..cli import run_guarded
    command = ["curl", "-fSL", "--retry", "2", "--connect-timeout", "20", "--continue-at", "-",
               "--output", str(path), url]
    code = run_guarded(command)
    if code:
        raise subprocess.CalledProcessError(code, command)


def pull(family, output=None):
    spec = MODELS[family]
    metadata, metadata_sha = metadata_for(spec)
    entries = selected_files(family, metadata)
    root = (Path(output).expanduser() if output else spec.path()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(repo=spec.repository, revision=spec.revision, status="downloading", files={},
                    metadata_sha256=metadata_sha, scope="Config/tokenizer/weights only; checkpoint Python is never executed.")
    manifest_path = root / "download-manifest.json"

    def save():
        temporary = root / ".download-manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(manifest_path)

    save()
    for entry in entries:
        path = root / entry["rfilename"]
        partial = path.with_name(path.name + ".part")
        if path.resolve().parent != root or partial.resolve().parent != root:
            raise ValueError("Checkpoint files must stay inside the destination.")
        digest = verified(path, entry)
        if digest is None and path.exists():
            raise ValueError(f"Existing file fails content verification: {path}")
        if digest is None:
            print(f"Downloading {path.name} ({entry['size']:,} bytes)", file=sys.stderr)
            fetch_file(f"https://huggingface.co/{spec.repository}/resolve/{spec.revision}/{quote(path.name, safe='')}", partial)
            digest = verified(partial, entry)
            if digest is None:
                raise ValueError(f"Downloaded file fails content verification: {path.name}")
            partial.replace(path)
        manifest["files"][path.name] = dict(bytes=entry["size"], sha256=digest,
            verified_against="LFS SHA256" if entry.get("lfs") else "Git blob SHA1")
        save()
    manifest["status"] = "verified"
    save()
    return root
