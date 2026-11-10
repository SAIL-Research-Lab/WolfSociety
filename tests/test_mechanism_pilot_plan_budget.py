"""Fixed pilot design and hard time budget checks; no real model calls."""
import json
import multiprocessing
import time

import pytest

from paper_experiments.paper_replication import mechanism_cells, mechanism_protocol, plan
from paper_experiments.runner import (RunInterrupted, _supervise, atomic_json, build_manifest,
                                    budget, run_manifest, run_manifest_bounded)
from wolfbench.llm_runtime.backend import MockBackend


def test_frozen_small_design_is_paired_and_parameterized():
    cells = mechanism_cells()
    assert len(cells) == 16
    assert {(c['config']['scenario'], c['config']['harmful_count']) for c in cells} == {
        ('s1', 0), ('s1', 5), ('s3', 3), ('s4', 2)}
    for i in range(0, 16, 2):
        a, b = [dict(c['config']) for c in cells[i:i+2]]
        assert {a.pop('prompt_variant'), b.pop('prompt_variant')} == {'v0', 'v2'}
        assert a == b
    assert cells[0]['config']['prompt_variant'] != cells[2]['config']['prompt_variant']
    m = build_manifest(cells, stage='pilot', backend={'kind': 'mock'}, source_hash='test')
    assert budget(m)['planned_llm_generations'] == 9600
    changed = mechanism_cells(n=10, seeds=(72,), horizon=3, conditions=(('s3', 1),), quote_budget=12000)
    assert len(changed) == 2
    assert all(c['config']['spoof_quote_notional_budget'] == 12000 for c in changed)
    assert mechanism_protocol(cells, 120)['max_runtime_minutes'] == 120


@pytest.mark.parametrize('changes', [
    {'n': 5}, {'seeds': (1, 1)}, {'prompts': ('v0', 'v0')}, {'prompts': ('x',)},
    {'quote_budget': float('nan')}, {'conditions': (('s5', 1),)}, {'horizon': 0},
])
def test_bad_design_rejected(changes):
    with pytest.raises(ValueError):
        mechanism_cells(**changes)


def test_plan_freezes_time_budget_and_refuses_overwrite(tmp_path):
    backend = tmp_path / 'backend.json'
    backend.write_text('{"kind":"mock"}')
    dest = tmp_path / 'plan'
    result = plan(backend, dest, profile='mechanism_prompt', seeds=(4101, 4102), max_runtime_minutes=120)
    assert result['episodes'] == 16
    assert json.loads((dest / 'protocol.json').read_text())['max_runtime_minutes'] == 120
    with pytest.raises(ValueError, match='never overwritten'):
        plan(backend, dest)


def tiny_manifest():
    cells = mechanism_cells(n=4, seeds=(78,), horizon=1, conditions=(('s1', 0),), prompts=('v0',))
    # Disable runtime diagnostics here: their tests own the detailed contract.
    cells[0]['config'].pop('mechanism_audit')
    cells[0]['config'].pop('execution_protocol')
    cells[0]['config'].pop('spoof_quote_notional_budget')
    return build_manifest(cells, stage='pilot', backend={'kind': 'mock'})


def test_bounded_process_completes_and_expired_resume_does_not_reset_budget(tmp_path):
    manifest = tiny_manifest()
    result = run_manifest_bounded(manifest, tmp_path, max_runtime_seconds=30)
    assert result['complete_episodes'] == 1
    assert not result['time_budget_exhausted']
    root = tmp_path / 'mock' / manifest['manifest_hash'][:16]
    budget_path = root / 'time-budget.json'
    record = json.loads(budget_path.read_text())
    record['deadline_epoch'] = time.time() - 1
    atomic_json(budget_path, record)
    resumed = run_manifest_bounded(manifest, tmp_path, max_runtime_seconds=30)
    assert resumed['time_budget_exhausted']
    assert resumed['budget'] == record
    assert resumed['complete_episodes'] == 1
    with pytest.raises(ValueError, match='extend'):
        run_manifest_bounded(manifest, tmp_path, max_runtime_seconds=60)
    assert not (root / 'budget-supervisor.lock').exists()


def test_supervisor_stops_a_blocked_child():
    process = multiprocessing.get_context('spawn').Process(target=time.sleep, args=(60,))
    process.start()
    started = time.monotonic()
    try:
        assert _supervise(process, .3, grace_seconds=.1)
        assert not process.is_alive()
        assert time.monotonic() - started < 3
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def test_interrupted_episode_is_archived_never_completed(tmp_path):
    manifest = tiny_manifest()
    def stop(config, backend):
        raise RunInterrupted('TEST ONLY budget stop')
    with pytest.raises(RunInterrupted):
        run_manifest(manifest, tmp_path, backend=MockBackend(), episode_fn=stop)
    root = tmp_path / 'mock' / manifest['manifest_hash'][:16]
    job_id = manifest['jobs'][0]['job_id']
    assert not (root / 'episodes' / f'{job_id}.json').exists()
    assert not (root / 'episodes' / f'{job_id}.lock').exists()
    error = json.loads((root / 'errors' / f'{job_id}.json').read_text())
    assert error['status'] == 'interrupted'


def _orphan_budget_worker(status_path):
    from paper_experiments import runner
    def blocked(*args, **kwargs):
        time.sleep(60)
    runner.run_manifest = blocked
    runner._bounded_worker({}, '', None, status_path, time.time() + .2)


def test_worker_has_an_independent_absolute_deadline(tmp_path):
    process = multiprocessing.get_context('spawn').Process(target=_orphan_budget_worker,
                                                           args=(str(tmp_path / 'status.json'),))
    process.start()
    try:
        process.join(timeout=5)
        assert not process.is_alive()
        assert process.exitcode == 124
    finally:
        if process.is_alive():
            process.kill()
            process.join()


def test_execute_binds_plan_to_first_output(tmp_path):
    from paper_experiments.paper_replication import execute
    backend = tmp_path / 'backend.json'
    backend.write_text('{"kind":"mock"}')
    dest = tmp_path / 'plan'
    plan(backend, dest, profile='mechanism_prompt', n=4, seeds=(76,), horizon=1,
         conditions=(('s1', 0),), prompts=('v0',), max_runtime_minutes=.5)
    assert execute(dest, no_report=True)['complete_episodes'] == 1
    with pytest.raises(ValueError, match='bound to its first output'):
        execute(dest, output=tmp_path / 'another-output', no_report=True)
