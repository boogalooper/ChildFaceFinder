import numpy as np
import pytest
from search_profiles import SEARCH_MODES


def fixture(e,tmp_path):
    p=tmp_path/'test.CR2'; p.touch(); stamp=e.file_stamp(p)
    ref=e.ReferenceSet(['A','B'],np.eye(3,dtype=np.float32)[:2],np.array([0,1]),2)
    r=e.ChildFaceFinder(e.Settings(**SEARCH_MODES['Углублённый']))
    def face(vec,bbox=(0,0,100,100),score=.9,source='full',reasons=()):
        return e.FaceRecord(np.array(vec,dtype=np.float32),bbox,tuple(map(float,bbox)),score,
                            quality_reasons=list(reasons),blur_score=100.,pose=(0.,0.,0.),source=source)
    def analysis(faces):
        return e.ImageAnalysis(p,faces,image_size=(500,500),source_stamp=stamp)
    return r,ref,face,analysis


def test_base_recovers_weak_overlapping_observation_without_removing_rejection(engine_module,tmp_path):
    r,refs,f,a=fixture(engine_module,tmp_path)
    base=a([f([1,0,0])]); deep=a([f([.8,0,.6],score=.2,source='tile',reasons=['closed eyes'])])
    assert r._preserve_base_observations(deep,base,refs)==(1,0,0)
    assert deep.faces[0].source=='base-preserved' and deep.faces[0].quality_reasons==['closed eyes']
    assert base.faces[0].source=='full' and not base.faces[0].quality_reasons


def test_base_recovers_missing_observation(engine_module,tmp_path):
    r,refs,f,a=fixture(engine_module,tmp_path)
    deep=a([f([0,1,0],bbox=(200,0,300,100),source='tile')])
    assert r._preserve_base_observations(deep,a([f([1,0,0])]),refs)==(0,1,0)
    assert len(deep.faces)==2


@pytest.mark.parametrize('case',['different_identity','different_vector','overlap_multiple','duplicate','weak_base','changed_file'])
def test_base_never_overrides_competing_or_unreliable_observations(engine_module,tmp_path,case):
    r,refs,f,a=fixture(engine_module,tmp_path); base=a([f([1,0,0])]); deep=a([])
    if case=='different_identity': deep.faces=[f([0,1,0],source='tile')]
    elif case=='different_vector': deep.faces=[f([0,0,1],score=.2,source='tile')]
    elif case=='overlap_multiple': deep.faces=[f([1,0,0],score=.2,source='tile'),f([0,1,0],bbox=(45,0,145,100),score=.2,source='tile')]
    elif case=='duplicate': deep.faces=[f([1,0,0],bbox=(200,0,300,100),source='tile')]
    elif case=='weak_base': base.faces[0].det_score=.5
    elif case=='changed_file': deep.path.write_bytes(b'changed')
    before=list(deep.faces)
    assert r._preserve_base_observations(deep,base,refs)[:2]==(0,0)
    assert deep.faces==before


def test_primary_profile_restored_on_cancel(engine_module,tmp_path):
    e=engine_module; r,refs,f,a=fixture(e,tmp_path); original=r.settings
    def fail(*args, **kwargs):
        assert kwargs['cache_only'] is True
        assert r.settings.search_depth=='standard' and not r.engine.settings.tile_enabled
        raise e.CancelledError('cancel')
    r._pipeline=fail
    with pytest.raises(e.CancelledError): r._preserve_primary_pass([a([])],refs,tmp_path)
    assert r.settings is r.engine.settings is original


def test_deep_run_merges_observation_before_matching_and_preserves_settings(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,f,a=fixture(e,tmp_path)
    base=a([f([1,0,0])]); deep=a([f([.8,0,.6],score=.2,source='tile',reasons=['closed eyes'])])
    profiles=[]; messages=[]; r.log=messages.append
    r.engine.initialize=lambda:None
    r._build_references=lambda *args:refs
    def pipeline(*args,**kw):
        profiles.append(r.settings.search_depth)
        assert bool(kw.get('cache_only')) == (r.settings.search_depth == 'standard')
        assert r.settings is r.engine.settings
        yield base if r.settings.search_depth=='standard' else deep
    r._pipeline=pipeline
    monkeypatch.setattr(e,'iter_candidate_files',lambda *args:[deep.path])
    monkeypatch.setattr(e,'cleanup_stale_temp_dirs',lambda:([],[]))
    result=r.run(tmp_path,tmp_path,tmp_path/'out.csv')
    assert profiles==['deep','standard'] and r.settings.search_depth=='deep'
    assert result.identified_faces==1 and result.rejected_pairs==1 and result.matched_pairs==0
    assert any('заменено наблюдений=1' in x for x in messages)
    assert not any('Session anchors: добавлено' in x for x in messages)


def test_missing_primary_cache_does_not_decode_or_infer(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,f,a=fixture(e,tmp_path)
    deep=a([f([.8,0,.6],score=.2,source='tile')])
    monkeypatch.setattr(e,'signature',lambda *args:'baseline')
    monkeypatch.setattr(e,'cache_path',lambda:tmp_path/'cache.sqlite3')
    monkeypatch.setattr(e,'decode_image',lambda *args:pytest.fail('must not decode a cache miss'))
    r.engine.analyze=lambda *args:pytest.fail('must not infer a cache miss')
    assert r._preserve_primary_pass([deep],refs,tmp_path)==[0,0,0]
    assert deep.faces[0].source=='tile'
