"""Regression tests for the two maintenance fixes in 4.13.1."""
import csv
import numpy as np
import pytest
from workflow import WorkflowOptions
from runtime_safety import exclusive_lock


@pytest.mark.parametrize('relation,allowed', [
    ('same', False), ('parent', False), ('ancestor', False),
    ('child', True), ('sibling', True), ('similar_name', True),
])
def test_reference_root_validation(tmp_path, relation, allowed):
    photos = tmp_path / 'parent' / 'shoot'
    photos.mkdir(parents=True)
    refs = {'same': photos, 'parent': photos.parent, 'ancestor': tmp_path,
            'child': photos / 'refs', 'sibling': photos.parent / 'refs',
            'similar_name': photos.with_name('shoot2')}[relation]
    refs.mkdir(parents=True, exist_ok=True)
    options = WorkflowOptions()
    if allowed:
        options.validate(refs, photos, tmp_path / 'result.csv')
    else:
        with pytest.raises(ValueError, match='эталонов'):
            options.validate(refs, photos, tmp_path / 'result.csv')


def test_reference_parent_rejected_before_models(engine_module, tmp_path):
    e = engine_module
    photos = tmp_path / 'shoot'; photos.mkdir()
    runner = e.ChildFaceFinder(e.Settings(workflow=WorkflowOptions()))
    runner.engine.initialize = lambda: pytest.fail('must validate before model initialization')
    with pytest.raises(ValueError, match='не должна содержать'):
        runner.run(tmp_path, photos, tmp_path / 'result.csv')
    assert not (tmp_path / 'result.csv').exists()


def build_runner(e, monkeypatch, photos, scenario, details=False):
    wf = WorkflowOptions(scenario=scenario, detailed_csv=details)
    runner = e.ChildFaceFinder(e.Settings(workflow=wf, preference_mode='off', search_depth='fast'))
    runner.engine.initialize = lambda: None
    p = photos / 'photo.CR2'; p.write_bytes(b'photo')
    face = e.FaceRecord(np.array([1., 0.], dtype=np.float32), (0, 0, 100, 100),
                        (0, 0, 100, 100), .95, blur_score=100., pose=(0., 0., 0.))
    monkeypatch.setattr(e, 'cleanup_stale_temp_dirs', lambda: ([], []))
    runner._pipeline = lambda paths, *args, **kwargs: [e.ImageAnalysis(path, [face]) for path in paths]
    runner._build_references = lambda *args: e.ReferenceSet(['Иван'], np.array([[1., 0.]], dtype=np.float32), np.array([0]), 1)
    return runner


def test_nested_reference_files_excluded(engine_module, monkeypatch, tmp_path):
    e = engine_module
    photos = tmp_path / 'shoot'; photos.mkdir()
    refs = photos / 'refs'; refs.mkdir()
    ref = refs / 'Иван.CR2'; ref.write_bytes(b'reference')
    runner = build_runner(e, monkeypatch, photos, 'references')
    p = photos / 'photo.CR2'
    monkeypatch.setattr(e, 'iter_candidate_files', lambda *args: [p, ref])
    result = runner.run(refs, photos, tmp_path / 'result.csv')
    assert result.photo_count == result.matched_pairs == 1
    assert ref.read_bytes() == b'reference'
    assert 'Иван.CR2' not in (tmp_path / 'result.csv').read_text(encoding='utf-8-sig')


def test_switch_modes_removes_only_obsolete_reports(engine_module, monkeypatch, tmp_path):
    e = engine_module
    photos = tmp_path / 'shoot'; photos.mkdir()
    refs = tmp_path / 'refs'; refs.mkdir()
    out = tmp_path / 'result.csv'
    runner = build_runner(e, monkeypatch, photos, 'discover', True)
    monkeypatch.setattr(e, 'iter_candidate_files', lambda *args: [photos / 'photo.CR2'])
    first = runner.run(None, photos, out)
    reports = [first.best_csv, first.rejected_csv, first.review_csv, first.provisional_csv]
    assert all(p and p.is_file() for p in reports)
    unrelated = tmp_path / 'other_review.csv'; unrelated.write_text('leave me alone')
    runner = build_runner(e, monkeypatch, photos, 'references', True)
    second = runner.run(refs, photos, out)
    assert not first.provisional_csv.exists()
    assert all(p.exists() for p in reports[:3])
    assert second.provisional_csv is None
    runner = build_runner(e, monkeypatch, photos, 'references', False)
    third = runner.run(refs, photos, out)
    assert all(not p.exists() for p in reports)
    assert third.best_csv is third.rejected_csv is third.review_csv is None
    assert out.exists() and unrelated.read_text() == 'leave me alone'
    runner = build_runner(e, monkeypatch, photos, 'discover', False)
    fourth = runner.run(None, photos, out)
    assert fourth.provisional_csv == first.provisional_csv
    assert fourth.provisional_csv.is_file()
    assert all(not p.exists() for p in reports[:3])


def test_preserve_nonreport_at_companion_path(engine_module, tmp_path):
    e = engine_module
    logs = []
    runner = e.ChildFaceFinder(e.Settings(), log=logs.append)
    out = tmp_path / 'result.csv'
    unrelated = tmp_path / 'result_review.csv'; unrelated.write_text('Personal;notes\nkeep;this')
    runner._remove_obsolete_csv(out, set())
    assert unrelated.read_text() == 'Personal;notes\nkeep;this'
    assert any('неизвестным форматом' in msg for msg in logs)


def test_failed_write_preserves_previous_obsolete_report(engine_module, monkeypatch, tmp_path):
    e = engine_module
    photos = tmp_path / 'shoot'; photos.mkdir()
    refs = tmp_path / 'refs'; refs.mkdir()
    out = tmp_path / 'result.csv'
    runner = build_runner(e, monkeypatch, photos, 'discover')
    monkeypatch.setattr(e, 'iter_candidate_files', lambda *args: [photos / 'photo.CR2'])
    first = runner.run(None, photos, out)
    previous = first.provisional_csv.read_bytes()
    runner = build_runner(e, monkeypatch, photos, 'references')
    def fail(*args):
        raise OSError('disk error')
    runner._write_csv_atomic = fail
    with pytest.raises(OSError, match='disk error'):
        runner.run(refs, photos, out)
    assert first.provisional_csv.read_bytes() == previous


def test_unconfirmed_report_lock_covers_cleanup(engine_module, tmp_path):
    e = engine_module
    photos = tmp_path / 'shoot'; photos.mkdir()
    refs = tmp_path / 'refs'; refs.mkdir()
    runner = e.ChildFaceFinder(e.Settings(workflow=WorkflowOptions()))
    runner.engine.initialize = lambda: pytest.fail('must lock before processing')
    with exclusive_lock(tmp_path / '.result_unconfirmed.csv.cff.lock'):
        with pytest.raises((RuntimeError, OSError)):
            runner.run(refs, photos, tmp_path / 'result.csv')
