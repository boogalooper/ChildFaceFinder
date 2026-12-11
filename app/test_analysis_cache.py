import os
from types import SimpleNamespace
import numpy as np
import analysis_cache as ac


def face(e):
    return e.FaceRecord(np.array([.6,.8], dtype=np.float32), (20,30,80,100), (20.2,30.,80.,100.),
                        .9, ['закрытые глаза'], 51.2, .08, .11, (1.,2.,3.), 'full', .71)


def test_cache_round_trip_preserves_every_field(engine_module, tmp_path):
    e = engine_module
    p = tmp_path/'фото.jpg'; p.write_bytes(b'original')
    a = e.ImageAnalysis(p, [face(e)], full_detected=2, tile_detected=1, tiles_used=2, image_size=(600,400))
    key = ac.file_stamp(p)
    with_pixels = ac.pixel_hash(np.zeros((2,2,3), dtype=np.uint8))
    cache = ac.AnalysisCache(tmp_path/'cache.sqlite3', 'sig', lambda _: None)
    cache.put(p, key, with_pixels, a)
    cache.close()
    cache = ac.AnalysisCache(tmp_path/'cache.sqlite3', 'sig', lambda _: None)
    b = cache.get(p,key,None,e.ImageAnalysis,e.FaceRecord)
    assert b.path == p and b.image_size == a.image_size and b.tiles_used == 2
    np.testing.assert_array_equal(b.faces[0].embedding, a.faces[0].embedding)
    for k in e.FaceRecord.__dataclass_fields__:
        if k != 'embedding':
            assert getattr(b.faces[0], k) == getattr(a.faces[0], k)
    b.faces[0].quality_reasons.append('changed in memory')
    assert cache.get(p,key,None,e.ImageAnalysis,e.FaceRecord).faces[0].quality_reasons == ['закрытые глаза']
    cache.close()


def test_pipeline_cache_stat_and_pixel_fallback(engine_module, monkeypatch, tmp_path):
    e = engine_module
    p = tmp_path/'photo.jpg'; p.write_bytes(b'a')
    db = tmp_path/'cache.sqlite3'
    monkeypatch.setattr(e,'cache_path',lambda:db)
    monkeypatch.setattr(e,'signature',lambda *args: 'ref' if args[2] else 'photo')
    counts = {'decode':0,'infer':0}
    image = np.zeros((2,2,3), dtype=np.uint8)
    def decode(*args):
        counts['decode'] += 1
        return image.copy()
    def infer(image, path):
        counts['infer'] += 1
        return e.ImageAnalysis(path,[face(e)],image_size=(2,2))
    monkeypatch.setattr(e,'decode_image',decode)
    def run(ref=False):
        runner = e.ChildFaceFinder(e.Settings())
        runner.engine.analyze = runner.engine.analyze_reference = infer
        return list(runner._pipeline([p],tmp_path,references=ref))
    assert run()[0].faces and counts == {'decode':1,'infer':1}
    assert run()[0].faces and counts == {'decode':1,'infer':1}
    # XMP-only change: file stamp differs but decoded pixels are identical.
    p.write_bytes(b'a+xmp')
    assert run()[0].faces and counts == {'decode':2,'infer':1}
    assert run()[0].faces and counts == {'decode':2,'infer':1}
    p.write_bytes(b'a+new image'); image[0,0] = 50
    assert run()[0].faces and counts == {'decode':3,'infer':2}
    assert run(True)[0].faces and counts == {'decode':4,'infer':3}


def test_signature_changes_for_analysis_not_matching(engine_module, tmp_path):
    e = engine_module
    p = tmp_path/'det.onnx'; p.write_bytes(b'model')
    engine = SimpleNamespace(provider='CUDAExecutionProvider',preference_model=None)
    s = e.Settings()
    def key(ref=False): return ac.signature(s,engine,ref,tmp_path)
    first = key(); assert first
    s.match_threshold=.38; s.ambiguity_margin=.05; s.inference_workers=1
    s.cache_max_mib=1024; s.cache_days=7
    assert key()==first
    s.detector_threshold=.25
    assert key()!=first
    s.detector_threshold=.18
    assert key()==first and key(True)!=first
    p.write_bytes(b'model update')
    assert key()!=first


def test_failed_and_incomplete_inference_not_cached(engine_module, tmp_path):
    e = engine_module
    p = tmp_path/'a.jpg'; p.touch(); stamp=ac.file_stamp(p)
    cache=ac.AnalysisCache(tmp_path/'cache.sqlite3','sig',lambda _:None)
    for a in [e.ImageAnalysis(p,[],error='failure'),e.ImageAnalysis(p,[],cacheable=False)]:
        cache.put(p,stamp,'pixels',a)
        assert cache.get(p,stamp,None,e.ImageAnalysis,e.FaceRecord) is None
    cache.close()


def test_corrupt_database_falls_back(tmp_path):
    db=tmp_path/'cache.sqlite3'; db.write_bytes(b'not a database')
    messages=[]
    cache=ac.AnalysisCache(db,'sig',messages.append)
    assert cache.db is None and cache.errors==1
    cache.close()
    assert any('продолжение без кэша' in m for m in messages)


def test_pixel_hash_respects_shape_and_contents():
    a=np.zeros((2,3,3),dtype=np.uint8)
    assert ac.pixel_hash(a)==ac.pixel_hash(a.copy())
    assert ac.pixel_hash(a)!=ac.pixel_hash(a.reshape(3,2,3))
    b=a.copy(); b[0,0,0]=1
    assert ac.pixel_hash(a)!=ac.pixel_hash(b)


def test_automatic_expiry_by_last_use_and_manual_clear(engine_module, tmp_path):
    import time
    e = engine_module
    db = tmp_path/'cache.sqlite3'
    old, recent = tmp_path/'old.jpg', tmp_path/'recent.jpg'
    for p in (old,recent): p.write_bytes(b'photo')
    c = ac.AnalysisCache(db,'sig',lambda _:None,days=0)
    for p in (old,recent): c.put(p,ac.file_stamp(p),'pixels',e.ImageAnalysis(p,[face(e)]))
    c.db.execute('UPDATE analyses SET used=? WHERE path=?',(int(time.time())-31*86400,c.path_key(old)))
    c.close()
    c=ac.AnalysisCache(db,'sig',lambda _:None,days=30)
    assert c.get(old,ac.file_stamp(old),None,e.ImageAnalysis,e.FaceRecord) is None
    assert c.get(recent,ac.file_stamp(recent),None,e.ImageAnalysis,e.FaceRecord) is not None
    c.close()
    settings=tmp_path/'settings.json';settings.write_text('settings')
    assert ac.clear_cache(db)==1
    assert ac.clear_cache(db)==0
    assert settings.read_text()=='settings' and old.read_bytes()==recent.read_bytes()==b'photo'


def test_size_limit_keeps_most_recent_entries(engine_module,tmp_path):
    e=engine_module
    db=tmp_path/'cache.sqlite3'
    c=ac.AnalysisCache(db,'sig',lambda _:None,days=0)
    paths=[tmp_path/f'{i}.jpg' for i in range(3)]
    for i,p in enumerate(paths):
        p.touch(); c.put(p,ac.file_stamp(p),'pixels',e.ImageAnalysis(p,[face(e)]))
        c.db.execute('UPDATE analyses SET used=? WHERE path=?',(i+1,c.path_key(p)))
    size=c.db.execute('SELECT length(data) FROM analyses LIMIT 1').fetchone()[0]
    c.close()
    c=ac.AnalysisCache(db,'sig',lambda _:None,max_bytes=int(size*1.5),days=0)
    assert [c.path_key(paths[-1])] == [x[0] for x in c.db.execute('SELECT path FROM analyses')]
    assert c.db.execute('SELECT sum(length(data)) FROM analyses').fetchone()[0]<=size*1.5
    c.close()


def test_refresh_after_xmp_validates_pixels_and_updates_all_signatures(engine_module,monkeypatch,tmp_path):
    e=engine_module
    db=tmp_path/'cache.sqlite3'
    monkeypatch.setattr(e,'cache_path',lambda:db)
    monkeypatch.setattr(e,'signature',lambda *args:'sig')
    image=np.zeros((2,2,3),dtype=np.uint8)
    original=ac.pixel_hash(image)
    photos=[tmp_path/'same.jpg',tmp_path/'changed.jpg']
    analyses=[]
    c=ac.AnalysisCache(db,'sig',lambda _:None)
    for p in photos:
        p.write_bytes(b'original')
        old=ac.file_stamp(p)
        a=e.ImageAnalysis(p,[face(e)],image_size=(2,2),source_stamp=old)
        analyses.append(a)
        for sig in ('sig','sig:local-v1:1,2,3,4'):
            c.key=sig;c.put(p,old,original,a)
        p.write_bytes(b'new metadata or new pixels')
    c.close()
    monkeypatch.setattr(e,'decode_image',lambda path,*args:image.copy() if path==photos[0] else image+1)
    runner=e.ChildFaceFinder(e.Settings())
    runner._refresh_written_cache(analyses,set(photos),tmp_path)
    c=ac.AnalysisCache(db,'sig',lambda _:None)
    for sig in ('sig','sig:local-v1:1,2,3,4'):
        c.key=sig
        assert c.get(photos[0],ac.file_stamp(photos[0]),None,e.ImageAnalysis,e.FaceRecord) is not None
        assert c.get(photos[1],ac.file_stamp(photos[1]),None,e.ImageAnalysis,e.FaceRecord) is None
    c.close()


def test_cache_only_pipeline_uses_current_entries_without_decoding(engine_module,monkeypatch,tmp_path):
    e=engine_module; p=tmp_path/'a.jpg'; p.touch(); q=tmp_path/'b.jpg'; q.touch()
    db=tmp_path/'cache.sqlite3'; key='std'
    c=ac.AnalysisCache(db,key,lambda _:None)
    c.put(p,ac.file_stamp(p),'pixels',e.ImageAnalysis(p,[face(e)],image_size=(600,400)))
    c.close()
    monkeypatch.setattr(e,'cache_path',lambda:db)
    monkeypatch.setattr(e,'signature',lambda *args:key)
    def fail(*a): raise AssertionError('no decode or inference in cache-only pass')
    monkeypatch.setattr(e,'decode_image',fail)
    r=e.ChildFaceFinder(e.Settings()); r.engine.analyze=fail
    assert [a.path for a in r._pipeline([p,q],tmp_path,cache_only=True)]==[p]
    p.write_bytes(b'changed')
    assert list(r._pipeline([p,q],tmp_path,cache_only=True))==[]
