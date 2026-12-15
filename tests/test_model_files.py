import hashlib
import json
import shutil

import pytest

from wolfbench.artifacts import canonical_hash
from wolfbench.society import model_files as audit


@pytest.fixture
def model(tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text('{"model_type":"sample"}')
    (root / "tokenizer.json").write_text("{}")
    (root / "tokenizer_config.json").write_text('{"chat_template":"hi"}')
    (root / "model.safetensors").write_bytes(b"fixture")
    return root


def test_snapshot_identity_uses_only_relative_asset_names_and_content(model, tmp_path):
    templates = model / "additional_chat_templates"
    templates.mkdir()
    (templates / "tools.jinja").write_text("one")
    (model / "chat_template.jinja").write_text("two")
    (model / "generation_config.json").write_text("{}")
    (model / "pytorch_model.bin").write_bytes(b"alternate weights")
    files = [
        {
            "path": p.relative_to(model).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sorted(model.rglob("*"))
        if p.is_file()
    ]
    identity = audit.model_files(model)
    assert identity == {
        "files": files,
        "total_bytes": sum(f["bytes"] for f in files),
        "sha256": canonical_hash(files),
    }
    copy = shutil.copytree(model, tmp_path / "copy")
    (copy / "README.md").write_text("ignored")
    (copy / "inference.py").write_text("raise RuntimeError()")
    assert audit.model_files(str(copy)) == identity
    for f in files:
        p = copy / f["path"]
        original = p.read_bytes()
        p.write_bytes(original + b" ")
        assert audit.model_files(copy)["sha256"] != identity["sha256"]
        p.write_bytes(original)


def test_snapshot_blob_links_and_escape(model, tmp_path):
    snapshot = tmp_path / "snapshots" / ("1" * 40)
    snapshot.mkdir(parents=True)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    for p in model.iterdir():
        name = hashlib.sha256(p.read_bytes()).hexdigest()
        shutil.copyfile(p, blobs / name)
        (snapshot / p.name).symlink_to("../../blobs/" + name)
    assert audit.model_files(model) == audit.model_files(snapshot)
    shard = snapshot / "model.safetensors"
    shard.unlink()
    shard.symlink_to(model / shard.name)
    with pytest.raises(ValueError, match="blob store"):
        audit.model_files(snapshot)


def test_tokenizer_identity_never_reads_model_weights_or_index(model, tmp_path):
    (model / "chat_template.jinja").write_text("hi")
    copy = shutil.copytree(model, tmp_path / "client")
    (copy / "model.safetensors").unlink()
    (model / "model.safetensors").unlink()
    (model / "model.safetensors").symlink_to(tmp_path / "missing")
    (model / "model.safetensors.index.json").write_bytes(b"")
    (model / "generation_config.json").write_text("{}")
    manifest = audit.tokenizer_files(model)
    assert audit.tokenizer_files(copy) == manifest
    assert [f["path"] for f in manifest["files"]] == [
        "chat_template.jinja",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    (copy / "chat_template.jinja").write_text("ho")
    assert audit.tokenizer_files(copy)["sha256"] != manifest["sha256"]
    (copy / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="vocabulary"):
        audit.tokenizer_files(copy)


@pytest.mark.parametrize("file", ["config.json", "tokenizer.json", "model.safetensors"])
def test_missing_file_and_empty_file_are_rejected(model, file):
    (model / file).unlink()
    with pytest.raises(ValueError):
        audit.model_files(model)
    (model / file).touch()
    with pytest.raises(ValueError, match="nonempty"):
        audit.model_files(model)


def test_unresolved_weights_are_rejected(model):
    (model / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="LFS"):
        audit.model_files(model)


def test_shard_index_must_cover_all_and_only_local_shards(model):
    index = model / "model.safetensors.index.json"
    first, second = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
    (model / "model.safetensors").rename(model / first)
    (model / second).write_bytes(b"part two")
    with pytest.raises(ValueError, match="indexed"):
        audit.model_files(model)

    def assign(value):
        index.write_text(json.dumps({"weight_map": {"a": first, "b": value, "c": first}}))

    for bad in (None, {}, "", "missing.safetensors", "../" + second, str(model / second)):
        assign(bad)
        with pytest.raises(ValueError, match="weight_map"):
            audit.model_files(model)
    assign(second)
    assert len(audit.model_files(model)["files"]) == 6
    (model / "extra.safetensors").write_bytes(b"extra")
    with pytest.raises(ValueError, match="weight_map"):
        audit.model_files(model)
    (model / "extra.safetensors").unlink()
    (model / second).unlink()
    assign(first)
    with pytest.raises(ValueError, match="incomplete numbered"):
        audit.model_files(model)


@pytest.mark.parametrize("name", ["config.json", "model.safetensors", "chat_template.jinja"])
def test_refuse_updates_during_snapshot(model, monkeypatch, name):
    sha = audit.file_sha256

    def replace_after_read(path):
        value = sha(path)
        if path.name == "tokenizer.json":
            (model / name).write_bytes(b"changed")
        return value

    monkeypatch.setattr(audit, "file_sha256", replace_after_read)
    with pytest.raises(ValueError, match="changed"):
        audit.model_files(model)
