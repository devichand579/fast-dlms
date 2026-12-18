"""Pinned identities, bounded verification and atomic checkpoint registration."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastdlms.models.download import metadata_for, pull, selected_files, verified
from fastdlms.models.registry import MODELS, checkpoint_path


def entry(name, body, lfs=False):
    value = dict(rfilename=name, size=len(body), blobId=hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest())
    if lfs:
        value["lfs"] = dict(sha256=hashlib.sha256(body).hexdigest())
    return value


class DownloadTests(unittest.TestCase):
    def fixture(self):
        bodies = {name: b"{}" for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja")}
        bodies["model.safetensors"] = b"tiny test checkpoint"
        metadata = dict(id=MODELS["nemotron"].repository, sha=MODELS["nemotron"].revision,
            siblings=[entry(name, body, name.endswith("safetensors")) for name, body in bodies.items()])
        return bodies, metadata

    def test_git_and_lfs_hashes_reject_same_length_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "file"
            for lfs in (True, False):
                identity = entry("file", b"good", lfs)
                path.write_bytes(b"good")
                self.assertEqual(verified(path, identity), hashlib.sha256(b"good").hexdigest())
                path.write_bytes(b"evil")
                self.assertIsNone(verified(path, identity))

    def test_excludes_checkpoint_code_and_optional_adapters(self):
        _, metadata = self.fixture()
        metadata["siblings"] += [entry("modeling_remote.py", b"code"), entry("lora/adapter_model.safetensors", b"other")]
        selected = selected_files("nemotron", metadata)
        self.assertFalse(any("/" in e["rfilename"] or e["rfilename"].endswith(".py") for e in selected))
        metadata["siblings"] = [e for e in metadata["siblings"] if e["rfilename"] != "model.safetensors"]
        with self.assertRaises(ValueError):
            selected_files("nemotron", metadata)

    def test_metadata_must_match_pinned_revision(self):
        _, metadata = self.fixture()
        metadata["sha"] = "0" * 40
        with patch("fastdlms.models.download.subprocess.run") as call:
            call.return_value.stdout = json.dumps(metadata).encode()
            with self.assertRaisesRegex(ValueError, "pinned model"):
                metadata_for(MODELS["nemotron"])

    def test_fresh_pull_verifies_then_reuses_files_without_download(self):
        bodies, metadata = self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            def fetch(url, path):
                path.write_bytes(bodies[path.name.removesuffix(".part")])
            with patch("fastdlms.models.download.metadata_for", return_value=(metadata, "metadata-hash")), \
                 patch("fastdlms.models.download.fetch_file", side_effect=fetch) as download:
                root = pull("nemotron", temporary)
                self.assertEqual(download.call_count, len(bodies))
                self.assertEqual(checkpoint_path("nemotron", root), root)
                download.reset_mock()
                pull("nemotron", temporary)
                download.assert_not_called()

    def test_failed_content_never_marks_checkpoint_verified(self):
        _, metadata = self.fixture()
        with tempfile.TemporaryDirectory() as temporary:
            with patch("fastdlms.models.download.metadata_for", return_value=(metadata, "hash")), \
                 patch("fastdlms.models.download.fetch_file", side_effect=lambda url, path: path.write_bytes(b"bad")):
                with self.assertRaisesRegex(ValueError, "verification"):
                    pull("nemotron", temporary)
            self.assertEqual(json.loads((Path(temporary) / "download-manifest.json").read_text())["status"], "downloading")
