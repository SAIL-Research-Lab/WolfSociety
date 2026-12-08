# Batch model controller adapter

`wolfbench.llm.controller` implements a **discrete candidate LLM policy**. Each
frozen LLM participant sends an independent chat request through `VLLMBackend`.
The model selects one candidate, and the adapter returns that exact `ActionBatch`.
It never substitutes a rule decision, forces an attack proposal, or treats a
failed model request as a hold action. This is an uncalibrated engineering
controller, not a validated human proxy or authorization for formal experiments.

## Integration API

```python
from wolfbench.llm.backend import VLLMBackend
from wolfbench.llm.controller import BatchLLMController, LLMDecisionInput

# Supply an already configured server and locally available model identifier.
# Creating this client does not contact the server; decide_batch sends requests.
backend = VLLMBackend(
    model="your-served-model-id",
    base_url="http://127.0.0.1:8000/v1",
    concurrency=16, request_timeout=120, retries=2,
    max_tokens=128, temperature=0.7,
    model_revision="your-pinned-revision",
    audit_path="requests.jsonl",
)
controller = BatchLLMController(backend, frozen_llm_ids=frozen_population_llm_ids)
inputs = [
    LLMDecisionInput(
        participant=participant,
        observation=public_observation,
        request_id="world/run/tick/owner",  # Unique logical identity, even across paired runs.
        seed=decision_seed,                 # Pair by world/owner/tick, independent of K.
        objective=own_objective,
        attack_phase=own_current_phase,
        proposed_action=own_optional_proposal,
        budget=runtime_common_budget,       # Includes the same quantity scaling as rule nodes.
    ),
    # Exactly one item for every frozen LLM participant, at the same tick.
]
decisions = controller.decide_batch(inputs)
# Only after the complete batch succeeds may the runtime execute any actions.
action = decisions[participant.agent_id].action
audit = controller.last_batch_audit
configuration = controller.describe()
backend.close()
```

The runtime owns market execution, action scheduling, common budgets and frozen
controller placement. The adapter requires every batch's participant IDs to
equal its `frozen_llm_ids`; it rejects rule participants, changing participant
profiles/resources, changed model settings, duplicate logical request IDs and
mixed decision ticks. A new controller represents a new frozen world/allocation.
The backend should be dedicated to that controller while it is active so that
counter differences are attributable to the batch. Backend authentication, if
needed, uses its existing `api_key` argument; no credential is added here.

## Information and action boundaries

Inputs are the existing immutable `Participant`, public `Observation`, own
objective and current attack phase. Observation fields are allowlisted, including
nested account, order and post fields. The adapter rejects peers' orders,
unobserved post parents, same-tick/future messages, future market timestamps,
expired/same-tick own orders, and inconsistent reservations. It receives no
population assignment, future stream or peer objective. Callers remain responsible
for not encoding privileged world information in the own-objective text or public
content they supply; structural checks cannot prove arbitrary prose is public.

The common menu contains hold, affordable limit buys/sells at two quote levels,
one-lot or affordable capped size, cancellation of up to four oldest own orders,
three fixed public opinion templates, and a forward of the first visible post.
Market and post choices can be combined under the same actual action budget.
An optional own-objective proposal is another selectable candidate. Every
candidate is validated against the runtime's supplied common budget and current
unreserved own resources. An invalid proposal aborts preflight rather than being
clipped or silently removed. Economic admission and fills remain the exchange's
responsibility; a market order in an explicit proposal may fill only partly.

The model's output schema is only `{"choice": integer}`. A per-request range
check and action validation follow the backend's JSON-schema validation. The
chosen index determines the returned action, including choosing hold instead of
the objective proposal. Fixed text templates and the discrete menu are material
policy restrictions and must be reported; this adapter does not generate free
form social messages or arbitrary prices/quantities.

`ControllerBatchError` means no action from the batch may be applied. Its `audit`
and `last_batch_audit` retain request identities, failure stage and reported usage.
There is no controller-level resampling or fallback. Backend retries are limited
to the already documented transport/HTTP failures, preserving request payloads.

## Evidence and status

`describe()` records the frozen IDs, candidate policy version, model/backend
provenance and explicit uncalibrated status. Each decision records the candidate
set hash, public observation hash and effective budget; backend audits contain
the full prompts, candidate actions, raw response and attempts. The batch audit
contains selected indices and action hashes. It does not claim that returned
actions were executed; the runtime records actual admission and execution.

`llm_calls` counts logical backend requests, including explicit mock requests.
Use `real_llm_calls`, `simulated_calls`, `simulated`, and `remote_attempts` to
distinguish them. Input/output token counts are differences in reported backend
usage, not estimates for missing usage. Missing/invalid usage counters remain in
`backend_stats_delta`.

CPU verification uses `MockBackend` only:

```sh
.venv/bin/python -m pytest tests/test_llm_controller.py -q
```

The tests check that differing model choices change actual exchange executions,
scaled budgets are respected, private/future data fail before dispatch, and one
invalid output blocks the complete batch without fallback. Mock is always
`simulated=True`, with zero real model calls. **Actual GPU environment acceptance
is not completed by these tests.** Model/tokenizer revisions, the running server,
device environment, structured-output compatibility, throughput and scheduling
reproducibility require a separate actual-server acceptance run. The adapter does
not set `gpu_environment_verified=True` or authorize a formal experiment.
