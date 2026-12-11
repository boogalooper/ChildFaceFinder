import pytest
from types import SimpleNamespace
from search_profiles import SEARCH_MODES, saved_search_mode, search_limits, search_candidate_slack
from analysis_cache import signature


@pytest.mark.parametrize('old,new',[('Быстрый','Стандартный'),('Улучшенный','Углублённый'),('Максимальный','Максимальный')])
def test_legacy_search_mode_preserves_detector(old,new):
    assert saved_search_mode({'search_mode':old})==new
    assert saved_search_mode({'search_profile':'Быстрый','search_mode':old})=='Быстрый'


def test_search_budget_increases():
    limits=[search_limits(v['search_depth'],690) for v in SEARCH_MODES.values()]
    assert limits[0]==(0,0,0,0)
    assert limits[1]==(207,4,69,2)
    assert all(all(a<b for a,b in zip(left,right)) for left,right in zip(limits,limits[1:]))


def test_fast_standard_share_primary_cache(engine_module,tmp_path):
    e=engine_module
    (tmp_path/'det.onnx').write_bytes(b'model')
    engine=SimpleNamespace(provider='CUDAExecutionProvider',preference_model=None)
    modes=[e.Settings(**cfg) for cfg in SEARCH_MODES.values()]
    keys=[signature(s,engine,False,tmp_path) for s in modes]
    assert keys[0]==keys[1] and len(set(keys))==3
    assert len({s.match_threshold for s in modes})==1
    assert len({s.ambiguity_margin for s in modes})==1


def test_fast_run_skips_extra_refinement(engine_module,monkeypatch,tmp_path):
    from test_missing_face_retry import fixture
    e=engine_module;refs,analyses,_,_=fixture(e,tmp_path)
    r=e.ChildFaceFinder(e.Settings(search_depth='fast'));r.engine.detector=object()
    r.engine.initialize=lambda:None
    r._build_references=lambda *args:refs;r._pipeline=lambda *args,**kw:analyses
    monkeypatch.setattr(e,'iter_candidate_files',lambda *args:[a.path for a in analyses])
    monkeypatch.setattr(e,'cleanup_stale_temp_dirs',lambda:([],[]))
    def fail(*args,**kwargs): pytest.fail('fast mode ran extra refinement')
    monkeypatch.setattr(e,'refine_reference_matches',fail)
    r._retry_reference_faces=fail;r._retry_missing_faces=fail
    result=r.run(tmp_path,tmp_path,tmp_path/'result.csv')
    assert result.detected_faces==result.identified_faces==8


def test_deeper_profiles_only_widen_preselection():
    assert [search_candidate_slack(k) for k in ('fast','standard','deep','maximum')]==[.08,.08,.10,.14]
