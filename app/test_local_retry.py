import numpy as np


def make_face(e, vec, score=.9, bbox=(30,30,90,90), reasons=None):
    return e.FaceRecord(np.asarray(vec,dtype=np.float32),bbox,tuple(map(float,bbox)),score,
                        quality_reasons=reasons or [], blur_score=90., pose=(0.,0.,0.))


def fixture(e, monkeypatch, tmp_path):
    r=e.ChildFaceFinder(e.Settings())
    r.engine.detector=object()
    monkeypatch.setattr(e,'decode_image',lambda *args:np.zeros((200,200,3),dtype=np.uint8))
    refs=e.ReferenceSet(['A','B'],np.eye(2,dtype=np.float32),np.arange(2),2)
    return r,refs,tmp_path/'a.jpg'


def test_retry_low_detector_recovers_preserves_quality_and_fbp(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,p=fixture(e,monkeypatch,tmp_path)
    f=make_face(e,[1.,0.],.17,reasons=['закрытые глаза']); f.preference_score=.6
    a=e.ImageAnalysis(p,[f],image_size=(200,200))
    details={id(f):(None,'',float('inf'),None,None,'низкая уверенность детектора')}
    r.engine.redetect_face=lambda *args:make_face(e,[1.,0.],.9,reasons=['нерезкое лицо'])
    recovered=r._retry_reference_faces([a],details,refs,refs,tmp_path)
    assert recovered=={id(f):'local-retry'} and details[id(f)][0]=='A'
    assert f.quality_reasons==['закрытые глаза','нерезкое лицо'] and f.preference_score==.6
    assert f.det_score==.9


def test_retry_skips_known_and_occupied_ids(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,p=fixture(e,monkeypatch,tmp_path)
    a=make_face(e,[1.,0.]); b=make_face(e,[1.,0.],.2,bbox=(100,100,160,160))
    data=e.ImageAnalysis(p,[a,b],image_size=(200,200))
    details={id(a):r._match_face(a,refs),id(b):(None,'',float('inf'),None,None,'weak')}
    def fail(*args): raise AssertionError('occupied ID must not trigger retry')
    r.engine.redetect_face=fail
    assert not r._retry_reference_faces([data],details,refs,refs,tmp_path)
    assert details[id(b)][0] is None


def test_retry_rejects_changed_identity(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,p=fixture(e,monkeypatch,tmp_path)
    f=make_face(e,[1.,0.],.2)
    a=e.ImageAnalysis(p,[f],image_size=(200,200))
    details={id(f):(None,'',float('inf'),None,None,'weak')}
    r.engine.redetect_face=lambda *args:make_face(e,[0.,1.])
    assert not r._retry_reference_faces([a],details,refs,refs,tmp_path)
    assert details[id(f)][0] is None and f.det_score==.2


def test_retry_rejects_two_proposals_same_target(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,p=fixture(e,monkeypatch,tmp_path)
    a=make_face(e,[1.,0.],.2); b=make_face(e,[1.,0.],.2,bbox=(100,100,160,160))
    data=e.ImageAnalysis(p,[a,b],image_size=(200,200))
    details={id(f):(None,'',float('inf'),None,None,'weak') for f in data.faces}
    r.engine.redetect_face=lambda image,bbox:make_face(e,[1.,0.],bbox=bbox)
    assert not r._retry_reference_faces([data],details,refs,refs,tmp_path)
    assert all(x[0] is None for x in details.values())


def test_retry_rejects_far_and_ambiguous_faces(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,p=fixture(e,monkeypatch,tmp_path)
    a=make_face(e,[-1.,0.],.2); b=make_face(e,[.7071068,.7071068],.2,bbox=(100,100,160,160))
    data=e.ImageAnalysis(p,[a,b],image_size=(200,200))
    details={id(f):(None,'',float('inf'),None,None,'weak') for f in data.faces}
    calls=[]; r.engine.redetect_face=lambda *args:calls.append(args)
    assert not r._retry_reference_faces([data],details,refs,refs,tmp_path)
    assert not calls


def test_local_crop_maps_to_full_frame_and_keeps_real_quality_image(engine_module,monkeypatch):
    e=engine_module; engine=e.FaceEngine(e.Settings())
    image=np.zeros((400,600,3),dtype=np.uint8); bbox=(150,100,210,160)
    calls=[]
    def detect(crop,source,w,h,xoff,yoff,reject_internal_tile_edges):
        calls.append((crop.shape,source,w,h,xoff,yoff,reject_internal_tile_edges))
        return [e.FaceCandidate(bbox,tuple(map(float,bbox)),np.zeros((5,2)),.91,source)]
    def analyze(full,candidates):
        assert full is image and candidates[0].bbox==bbox
        return [make_face(e,[1.,0.],bbox=bbox)]
    monkeypatch.setattr(engine,'_detect_candidates',detect)
    monkeypatch.setattr(engine,'_analyze_candidates',analyze)
    assert engine.redetect_face(image,bbox).bbox==bbox
    assert calls==[((162,162,3),'local-retry',600,400,99,49,True)]


def test_retry_skips_changed_source(engine_module,monkeypatch,tmp_path):
    e=engine_module; r,refs,p=fixture(e,monkeypatch,tmp_path)
    p.write_bytes(b'old')
    f=make_face(e,[1.,0.],.17)
    a=e.ImageAnalysis(p,[f],image_size=(200,200),source_stamp=e.file_stamp(p))
    p.write_bytes(b'new pixels')
    details={id(f):(None,'',float('inf'),None,None,'weak')}
    calls=[]; r.engine.redetect_face=lambda *args:calls.append(args)
    assert not r._retry_reference_faces([a],details,refs,refs,tmp_path)
    assert not calls


def test_parallel_local_cache_reuses_positive_and_negative_results(engine_module,monkeypatch,tmp_path):
    from collections import defaultdict
    import threading
    e=engine_module
    monkeypatch.setattr(e,'cache_path',lambda:tmp_path/'cache.sqlite3')
    monkeypatch.setattr(e,'signature',lambda *args:'primary')
    r=e.ChildFaceFinder(e.Settings(inference_workers=2))
    paths=[tmp_path/'positive.jpg',tmp_path/'negative.jpg']
    for p in paths:p.write_bytes(b'original')
    calls=[];decodes=[]; barrier=threading.Barrier(2)
    def decode(path,*args):
        decodes.append(path)
        return np.full((200,200,3),paths.index(path),dtype=np.uint8)
    def detect(image,bbox):
        calls.append(int(image[0,0,0]));barrier.wait(timeout=5)
        return make_face(e,[1.,0.],bbox=bbox) if image[0,0,0]==0 else None
    monkeypatch.setattr(e,'decode_image',decode)
    r.engine.redetect_face=detect
    def run():
        jobs={p:[(e.ImageAnalysis(p,[],image_size=(200,200),source_stamp=e.file_stamp(p)),(30,30,90,90),None)] for p in paths}
        return list(r._local_observations(jobs,tmp_path,defaultdict(int)))
    results=run()
    assert [row[0] for row in results]==paths and sorted(calls)==[0,1]
    assert results[0][3][0][0] is not None and results[1][3][0]==(None,None)
    assert len(decodes)==2
    results=run()
    assert len(calls)==2 and len(decodes)==2
    # Metadata-only edits still reuse successful and empty results by pixel hash.
    for p in paths:p.write_bytes(b'original plus XMP')
    results=run()
    assert len(calls)==2 and len(decodes)==4 and results[1][3][0]==(None,None)


def test_local_inference_exception_is_not_cached(engine_module,monkeypatch,tmp_path):
    from collections import defaultdict
    e=engine_module
    monkeypatch.setattr(e,'cache_path',lambda:tmp_path/'cache.sqlite3')
    monkeypatch.setattr(e,'signature',lambda *args:'primary')
    r=e.ChildFaceFinder(e.Settings())
    p=tmp_path/'a.jpg';p.write_bytes(b'photo')
    a=e.ImageAnalysis(p,[],image_size=(200,200),source_stamp=e.file_stamp(p))
    monkeypatch.setattr(e,'decode_image',lambda *args:np.zeros((200,200,3),np.uint8))
    def fail(*args):raise RuntimeError('transient error')
    r.engine.redetect_face=fail
    jobs={p:[(a,(30,30,90,90),None)]}
    assert list(r._local_observations(jobs,tmp_path,defaultdict(int)))[0][3][0][1]=='ошибка детекции'
    r.engine.redetect_face=lambda *args:make_face(e,[1.,0.])
    assert list(r._local_observations(jobs,tmp_path,defaultdict(int)))[0][3][0][0] is not None
