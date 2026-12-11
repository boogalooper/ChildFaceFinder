"""Conservative fragment recovery and cheap maximum-depth exclusions."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from analysis_cache import AnalysisCache, file_stamp, pixel_hash, pack, unpack
from identity_catalog import _gallery, recognition_issues
from identity_refinement import merge_fragments, refine_neighbours
from search_profiles import SEARCH_MODES
from test_identity_catalog import angled


def groups(*angles):
    result = []
    for i, values in enumerate(angles):
        vectors = [angled(v).embedding for v in values]
        result.append(dict(name=None, photos={(i,j) for j in range(len(values))},
                           members=[(i,j) for j in range(len(values))], vectors=vectors,
                           gallery=_gallery(vectors)))
    return result


def merge(items):
    return merge_fragments(items,.45,.32,.04,lambda:None,lambda _:None,gallery_builder=_gallery)


def test_multiple_rounds_recompute_support_and_check_full_diameter():
    items = groups([0,5],[35,40],[50,55])
    assert len(merge(items)) == 1
    items = groups([0,5],[25,30],[60,65])
    result = merge(items)
    assert len(result)==2
    for g in result:
        v=np.stack(g['vectors'])
        assert np.max(1-v@v.T)<=.45+1e-6


@pytest.mark.parametrize('case,expected', [('valid',1),('duplicate_views',2),('cooccurrence',2),('two_saved',2),('outlier',2)])
def test_singleton_requires_independent_views_and_no_conflict(case,expected):
    items = groups([0,20,40],[53])
    if case=='duplicate_views': items=groups([0,39,40],[53])  # the only strict views are nearly identical
    if case=='cooccurrence': items[1]['photos']={next(iter(items[0]['photos']))}
    if case=='two_saved': items[0]['name']='A';items[1]['name']='B'
    if case=='outlier': items=groups([-10,20,40],[53])
    assert len(merge(items))==expected


@pytest.mark.parametrize('case,accepted', [('valid',True),('time',False),('missing_time',False),('position',False),('anchor',False),('wrong_face',False),('duplicate',False)])
def test_discover_context_tolerates_unrelated_people_and_number_gaps(tmp_path,case,accepted):
    names=['A','B','C','D','E']
    angles=dict(A=-40,B=140,C=-140,D=40,E=100)
    galleries=[np.stack([angled(angles[n]).embedding]) for n in names]
    analyses,details,anchors=[],{},set()
    for i,number in enumerate([1,3,5]):
        p=tmp_path/f'IMG_{number:04}.jpg'
        exif=Image.Exif()
        if case!='missing_time' or i!=1:
            exif[36867]='2026:12:04 12:00:00' if case!='time' or i!=2 else '2026:12:04 12:05:00'
        Image.new('RGB',(16,16)).save(p,exif=exif)
        faces=[]
        for k,name in enumerate(['A','B','C']+(['E'] if i==2 else [])):
            f=angled(angles[name]); f.bbox=(40+160*k,40,140+160*k,140)
            if i==1 and name=='A':
                f=angled(90 if case=='wrong_face' else 0,detector=.5)
                f.bbox=(40,40,140,140) if case!='position' else (40,200,140,300)
                unknown=f; details[id(f)]=(None,'A',.234,'D',.234,'ambiguous')
            else:
                details[id(f)]=(name,name,0.,None,None,None)
                if not (case=='anchor' and name=='C' and i==1): anchors.add(id(f))
            faces.append(f)
        if i==1 and case=='duplicate':
            f=angled(0,detector=.1);f.bbox=unknown.bbox
            faces.append(f);details[id(f)]=(None,'',float('inf'),None,None,'weak')
        analyses.append(SimpleNamespace(path=p,faces=faces,image_size=(800,400)))
    refine_neighbours(analyses,details,names,galleries,.45,.04,
                      lambda f,**kw:not recognition_issues(f,**kw),lambda:None,lambda _:None,
                      anchor_ids=anchors,discovery_context=True,max_filename_gap=5)
    assert (details[id(unknown)][0]=='A')==accepted


def candidate(e, x, size, score):
    box=(x,20,x+size,20+size)
    return e.FaceCandidate(box,tuple(map(float,box)),np.zeros((5,2),np.float32),score,'tile')


def record(e,c):
    return e.FaceRecord(np.array([1.,0.],np.float32),c.bbox,c.raw_bbox,c.det_score,source=c.source,blur_score=100.)


@pytest.mark.parametrize('depth,discover,expected', [('maximum',True,1),('maximum',False,2),('deep',True,3),('standard',True,3)])
def test_prefilter_keeps_geometry_and_skips_only_impossible_candidates(engine_module,monkeypatch,tmp_path,depth,discover,expected):
    e=engine_module; eng=e.FaceEngine(e.Settings(search_depth=depth));eng.discovery_mode=discover
    candidates=[candidate(e,0,20,.9),candidate(e,100,80,.22),candidate(e,200,80,.9)]
    monkeypatch.setattr(eng,'_detect_candidates',lambda *a,**kw:candidates)
    monkeypatch.setattr(eng,'_tile_candidates',lambda *a:([],0))
    seen=[]
    def analyze(image,cs):
        seen.extend(cs);return [record(e,c) for c in cs]
    monkeypatch.setattr(eng,'_analyze_candidates',analyze)
    scored=[]
    eng.preference_model=SimpleNamespace(score_records=lambda image,rs:scored.extend(rs))
    result=eng.analyze(np.zeros((400,400,3),np.uint8),tmp_path/'a.jpg')
    assert result.cacheable and len(result.faces)==3 and len(seen)==len(scored)==expected
    for f in result.faces:
        if f.analysis_skipped:
            assert not f.embedding.size and recognition_issues(f)
            assert f.bbox in [c.bbox for c in candidates]
    restored=unpack(pack(result),result.path,e.ImageAnalysis,e.FaceRecord)
    assert [f.analysis_skipped for f in restored.faces]==[f.analysis_skipped for f in result.faces]


def test_legacy_full_cache_is_reused_and_not_destroyed(engine_module,monkeypatch,tmp_path):
    e=engine_module; p=tmp_path/'a.jpg';p.write_bytes(b'old photo');db=tmp_path/'cache.sqlite3'
    r=e.ChildFaceFinder(e.Settings(**SEARCH_MODES['Максимальный']));r.engine.discovery_mode=True
    records=[record(e,candidate(e,0,20,.9)),record(e,candidate(e,100,80,.22)),record(e,candidate(e,200,80,.9))]
    image=np.zeros((400,400,3),np.uint8)
    c=AnalysisCache(db,'old',lambda _:None);c.put(p,file_stamp(p),pixel_hash(image),e.ImageAnalysis(p,records));c.close()
    monkeypatch.setattr(e,'signature',lambda *args:'old');monkeypatch.setattr(e,'cache_path',lambda:db)
    monkeypatch.setattr(e,'decode_image',lambda *args:pytest.fail('must use cache'))
    r.engine.analyze=lambda *args:pytest.fail('must use cache')
    result=list(r._pipeline([p],tmp_path))[0]
    assert [f.analysis_skipped for f in result.faces]==[True,True,False]
    r.engine.discovery_mode=False
    result=list(r._pipeline([p],tmp_path))[0]
    assert [f.analysis_skipped for f in result.faces]==[True,False,False]
    c=AnalysisCache(db,'old',lambda _:None)
    assert not any(f.analysis_skipped for f in c.get(p,file_stamp(p),None,e.ImageAnalysis,e.FaceRecord).faces)
    c.close()


def test_new_discovery_cache_does_not_replace_reference_analysis(engine_module,monkeypatch,tmp_path):
    e=engine_module; p=tmp_path/'a.jpg';p.touch();db=tmp_path/'cache.sqlite3'
    r=e.ChildFaceFinder(e.Settings(**SEARCH_MODES['Максимальный']));r.engine.discovery_mode=True
    monkeypatch.setattr(e,'signature',lambda *args:'old');monkeypatch.setattr(e,'cache_path',lambda:db)
    monkeypatch.setattr(e,'decode_image',lambda *args:np.zeros((400,400,3),np.uint8))
    c=candidate(e,0,80,.22); calls=[]
    def infer(image,path):
        calls.append(r.engine.discovery_mode)
        return e.ImageAnalysis(path,[r.engine._geometry_only(c) if r.engine.discovery_mode else record(e,c)])
    r.engine.analyze=infer
    assert list(r._pipeline([p],tmp_path))[0].faces[0].analysis_skipped
    assert list(r._pipeline([p],tmp_path))[0].faces[0].analysis_skipped
    r.engine.discovery_mode=False
    assert not list(r._pipeline([p],tmp_path))[0].faces[0].analysis_skipped
    assert not list(r._pipeline([p],tmp_path))[0].faces[0].analysis_skipped
    assert calls==[True,False]


def test_reference_variant_can_supply_discovery_without_inference(engine_module,monkeypatch,tmp_path):
    e=engine_module; p=tmp_path/'a.jpg';p.touch();db=tmp_path/'cache.sqlite3'
    r=e.ChildFaceFinder(e.Settings(**SEARCH_MODES['Максимальный']))
    monkeypatch.setattr(e,'signature',lambda *args:'old');monkeypatch.setattr(e,'cache_path',lambda:db)
    c=AnalysisCache(db,'old:prefilter-v1-references',lambda _:None)
    c.put(p,file_stamp(p),'pixels',e.ImageAnalysis(p,[record(e,candidate(e,0,80,.22))]));c.close()
    r.engine.discovery_mode=True
    monkeypatch.setattr(e,'decode_image',lambda *args:pytest.fail('reference cache must be sufficient'))
    r.engine.analyze=lambda *args:pytest.fail('reference cache must be sufficient')
    assert list(r._pipeline([p],tmp_path))[0].faces[0].analysis_skipped


def test_cooccurring_lookalikes_do_not_defer_each_other_but_block_ambiguous_bridge(tmp_path):
    from identity_catalog import assign_identities
    faces=[angled(0),angled(0),angled(0)]
    for i,f in enumerate(faces): f.bbox=(120*i,0,120*i+100,100)
    other=angled(0)
    analyses=[SimpleNamespace(path=tmp_path/'a.jpg',faces=faces),
              SimpleNamespace(path=tmp_path/'b.jpg',faces=[other])]
    names,_,ids=assign_identities(analyses,tmp_path,.45,.04,lambda:None)
    assert len(names)==3 and len({ids[id(f)] for f in faces})==3
    assert id(other) not in ids
