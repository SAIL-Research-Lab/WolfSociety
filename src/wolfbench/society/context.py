"""Measure the actual templated inputs of verified batches without sending requests."""

from collections import defaultdict
from math import ceil
from pathlib import Path
from threading import Lock

from wolfbench.artifacts import canonical_hash, read_json
from wolfbench.llm.backend import validate_server_manifest

from .llm import OUTPUT_TOKENS
from .matrix import campaign_plan
from .model_files import tokenizer_files, tokenizer_versions


class PromptCounter:
    """Count the same two messages as the controller, never padded or truncated."""

    def __init__(self, directory, identity=None):
        directory = Path(directory).resolve(strict=True)
        files = tokenizer_files(directory)
        try:
            packages = tokenizer_versions()
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ValueError("use the serving environment's tokenizer packages") from exc
        if identity is not None and (
            identity.get("tokenizer_files_sha256") != files["sha256"]
            or identity.get("tokenizer_packages") != packages
        ):
            raise ValueError("local tokenizer or package versions differ from the launch")
        tokenizer = AutoTokenizer.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False
        )
        template = tokenizer.get_chat_template()
        if not template or tokenizer_files(directory) != files:
            raise ValueError("missing chat template or tokenizer changed during load")
        markers = [
            {"role": "system", "content": "study_system_3d7"},
            {"role": "user", "content": "study_observation_7ab"},
        ]
        rendered = tokenizer.apply_chat_template(
            markers, tokenize=False, add_generation_prompt=True
        )
        if not isinstance(rendered, str) or any(rendered.count(m["content"]) != 1 for m in markers):
            raise ValueError("chat template drops or duplicates system or user content")
        self.tokenizer = tokenizer
        self.lock = Lock()
        self.evidence = {
            "tokenizer_files_sha256": files["sha256"],
            "tokenizer_packages": packages,
            "template_sha256": canonical_hash(template),
            "tokenizer_class": type(tokenizer).__name__,
        }

    def __call__(self, request):
        messages = [
            {"role": "system", "content": request.system},
            {"role": "user", "content": request.user},
        ]
        # Fast tokenizers can change shared padding/truncation state on encode.
        with self.lock:
            ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                truncation=False,
                padding=False,
            )
        if not isinstance(ids, list) or not ids or type(ids[0]) is not int:
            raise ValueError("expected one nonempty token sequence from the chat template")
        return len(ids)


def context_report(
    bundle,
    plan,
    batches,
    tokenizer_dir,
    *,
    server_manifest=None,
    model=None,
    revision=None,
    base_url="http://127.0.0.1:8000/v1",
    max_model_len=None,
):
    """Reconstruct every distinct request, including warmups and incremental tails."""
    from .runner import _analyze_batch

    if not batches or canonical_hash(plan) != canonical_hash(campaign_plan(bundle)):
        raise ValueError("context audit requires batches and the original frozen plan")
    server = None
    if server_manifest is not None:
        server = validate_server_manifest(
            server_manifest, model=model, revision=revision, base_url=base_url
        )
        limit = server["identity"]["max_model_len"]
        if max_model_len is not None and max_model_len != limit:
            raise ValueError("context length differs from the declared service")
    elif model is not None or revision is not None:
        raise ValueError("model and revision require a launch manifest")
    else:
        limit = 8192 if max_model_len is None else max_model_len
    if type(limit) is not int or limit <= OUTPUT_TOKENS:
        raise ValueError("insufficient context for the configured output")
    counter = PromptCounter(tokenizer_dir, server["identity"] if server else None)
    lengths, checks = defaultdict(list), defaultdict(int)
    observed = set()
    study, seen = {}, set()

    def record(group, request, reported):
        stage = group["stage"]
        measured = counter(request)
        observed.add(canonical_hash(group))
        lengths[stage].append(measured)
        if reported is not None and measured != reported:
            checks[stage] += 1

    for path in batches:
        batch = Path(path)
        config = read_json(batch / "check_plan.json")
        if config["campaign"]["plan_sha256"] != plan["plan_sha256"]:
            raise ValueError("context batch differs from the intended campaign")
        backend = config["backend"]
        if backend["kind"] == "real" and (
            not server or backend["server_manifest"]["identity"] != server["identity"]
        ):
            raise ValueError("real prompt audit requires the matching service identity")
        _analyze_batch(batch, study, seen, on_request=record)
    if not observed:
        raise ValueError("no verified model requests in the selected batches")

    stages = {}
    for stage in sorted({g["stage"] for g in plan["groups"]}):
        groups = {
            canonical_hash(g) for g in plan["groups"] if g["stage"] == stage and g["llm_count"]
        }
        values = sorted(lengths[stage])
        stages[stage] = {
            "planned_model_groups": len(groups),
            "observed_model_groups": len(groups & observed),
            "requests": len(values),
            "p95_prompt_tokens": values[ceil(0.95 * len(values)) - 1] if values else None,
            "max_prompt_tokens": values[-1] if values else None,
            "minimum_headroom": limit - OUTPUT_TOKENS - values[-1] if values else None,
            "overflow": sum(n + OUTPUT_TOKENS > limit for n in values),
            "usage_disagreements": checks[stage],
        }
    return {
        "plan_sha256": plan["plan_sha256"],
        "server_identity_sha256": server["identity_sha256"] if server else None,
        "tokenizer": counter.evidence,
        "max_model_len": limit,
        "reserved_output_tokens": OUTPUT_TOKENS,
        "backend": study["identity"][2],
        "verified_groups_with_prompts": len(observed),
        "verified_requests": sum(map(len, lengths.values())),
        "stages": stages,
        "scope": "observed_inputs_only",
        "engineering_passed": not any(
            r["overflow"] or r["usage_disagreements"] for r in stages.values()
        ),
        "requests_sent": 0,
    }
