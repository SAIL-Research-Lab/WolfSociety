"""Content identity for a local Hugging Face safetensors snapshot, without loading a model."""

import re
import stat
from importlib.metadata import version
from pathlib import Path

from wolfbench.artifacts import canonical_hash, file_sha256, read_json

_INDEX = "model.safetensors.index.json"
_TOKENIZERS = {
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer.tiktoken",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.txt",
}
_AUXILIARY = {
    "config.json",
    "tokenizer_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
}


def _assets(root, include_weights):
    for p in root.iterdir():
        if p.name in ("additional_chat_templates", "chat_templates"):
            if p.is_symlink() or not p.is_dir():
                raise ValueError("expected a local template directory")
            yield from p.glob("*.jinja")
        elif p.name in _TOKENIZERS | _AUXILIARY or p.name.endswith(".jinja"):
            yield p
        elif include_weights and p.name.endswith(
            ("_config.json", ".index.json", ".safetensors", ".bin")
        ):
            yield p


def _inventory(root, include_weights):
    entries = {}
    for p in _assets(root, include_weights):
        target = p.resolve(strict=True)
        # A downloaded snapshot normally links each file to its own repo's blob store.
        if target != p and not (
            root.parent.name == "snapshots" and target.parent == root.parent.parent / "blobs"
        ):
            raise ValueError("file link outside the expected snapshot blob store")
        s = target.stat()
        if not stat.S_ISREG(s.st_mode) or not s.st_size:
            raise ValueError("expected nonempty regular model files")
        name = p.relative_to(root).as_posix()
        entries[name] = (target, s.st_size, s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns)
    return entries


def _check_layout(entries, include_weights):
    names = entries.keys()
    if "config.json" not in names or not isinstance(read_json(entries["config.json"][0]), dict):
        raise ValueError("expected model config.json")
    if not _TOKENIZERS.intersection(names) and not {"vocab.json", "merges.txt"} <= names:
        raise ValueError("missing tokenizer vocabulary")
    if not include_weights:
        return
    weights = {name for name in names if name.endswith(".safetensors")}
    indices = {name for name in names if name.endswith(".safetensors.index.json")}
    if not indices and weights == {"model.safetensors"}:
        return
    if indices != {_INDEX} or not weights:
        raise ValueError("expected model.safetensors or indexed safetensors shards")
    index = read_json(entries[_INDEX][0])
    mapping = index.get("weight_map") if isinstance(index, dict) else None
    # Never open a path supplied by the index. Match only actual, local basenames.
    if (
        not isinstance(mapping, dict)
        or any(not k or not isinstance(v, str) or "\\" in v for k, v in mapping.items())
        or set(mapping.values()) != weights
    ):
        raise ValueError("weight_map must name exactly the local safetensors shards")
    numbers = {
        (int(m[1]), int(m[2]))
        for name in weights
        if (m := re.fullmatch(r"model-(\d+)-of-(\d+)\.safetensors", name))
    }
    if numbers and numbers != {(i + 1, len(weights)) for i in range(len(weights))}:
        raise ValueError("incomplete numbered safetensors shard set")


def _manifest(root, *, include_weights):
    directory = Path(root).resolve(strict=True)
    before = _inventory(directory, include_weights)
    _check_layout(before, include_weights)
    files = []
    for name, (target, size, *_) in sorted(before.items()):
        with target.open("rb") as stream:
            if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError("unresolved Git LFS pointer in model files")
        files.append({"path": name, "bytes": size, "sha256": file_sha256(target)})
    if (
        Path(root).resolve(strict=True) != directory
        or _inventory(directory, include_weights) != before
    ):
        raise ValueError("model files changed during hashing")
    return {
        "files": files,
        "total_bytes": sum(f["bytes"] for f in files),
        "sha256": canonical_hash(files),
    }


def model_files(root: str | Path) -> dict:
    """Hash the local model and tokenizer files. This does not certify the live server."""
    return _manifest(root, include_weights=True)


def tokenizer_files(root: str | Path) -> dict:
    """Use the same tokenizer identity on the host and a client without weight files."""
    return _manifest(root, include_weights=False)


def tokenizer_versions():
    return {name: version(name) for name in ("transformers", "tokenizers", "jinja2")}


def local_snapshot(root):
    """Attach the file lists to the launch, not to every single decision."""
    model = model_files(root)
    tokenizer = tokenizer_files(root)
    if not all(entry in model["files"] for entry in tokenizer["files"]):
        raise ValueError("tokenizer changed after model inventory")
    return {"model": model, "tokenizer": tokenizer, "packages": tokenizer_versions()}


def snapshot_identity(snapshot):
    """Bind a portable digest of the local launch inventory to the study slot."""
    for key in ("model", "tokenizer"):
        part = snapshot[key]
        if (
            not part["files"]
            or part["sha256"] != canonical_hash(part["files"])
            or part["total_bytes"] != sum(f["bytes"] for f in part["files"])
        ):
            raise ValueError("model inventory differs from its digest")
    if not all(entry in snapshot["model"]["files"] for entry in snapshot["tokenizer"]["files"]):
        raise ValueError("tokenizer inventory differs from model snapshot")
    weights = sorted(
        f["sha256"] for f in snapshot["model"]["files"] if f["path"].endswith(".safetensors")
    )
    if not weights or set(snapshot["packages"]) != {"transformers", "tokenizers", "jinja2"}:
        raise ValueError("incomplete local model inventory")
    return {
        "model_files_sha256": snapshot["model"]["sha256"],
        "weight_files_sha256": canonical_hash(weights),
        "tokenizer_files_sha256": snapshot["tokenizer"]["sha256"],
        "tokenizer_packages": snapshot["packages"],
    }
