"""Independent gallery recovery and motion-compensated temporal evidence."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from discovery_context import context_slots
from identity_catalog import assign_identities
from test_discovery_47 import setup_scene, vector
from test_local_retry import make_face


@pytest.mark.parametrize('case,expected', [('translation',True),('inconsistent',False),('target_only',False)])
def test_merge_compensates_shared_translation(tmp_path,case,expected):
    aa=setup_scene(tmp_path)
    for i,f in enumerate(aa[1].faces):
        dx=60 if case=='translation' else ((60 if i!=2 else -60) if case=='inconsistent' else (60 if i==0 else 0))
        x,y,X,Y=f.bbox
        f.bbox=(x+dx,y,X+dx,Y)
    _,_,ids=assign_identities(aa,tmp_path,.45,.04,lambda:None,contextual=True)
    assert (ids[id(aa[0].faces[0])]==ids[id(aa[1].faces[0])])==expected


def gallery_scene(e,tmp_path,case):
    """No adjacent numbers or temporal geometry; two real supporting photos."""
    aa=[]
    details={}
    anchors=set()
    v1,v2=vector(0),vector(5)
    for i,v in enumerate((v1,v2)):
        f=make_face(e,v,bbox=(20,20,100,100))
        a=e.ImageAnalysis(tmp_path/('first.jpg' if i==0 else 'second.jpg'),[f])
        a.path.write_bytes(b'anchor')
        aa.append(a)
        details[id(f)]=('A','A',0.,None,None,None)
        if case!='single_anchor' or i==0:
            anchors.add(id(f))
    if case=='same_photo':
        aa[1].path=aa[0].path
    v=vector(60 if case in ('no_improvement','valid') else 100 if case=='far' else 40)
    f=make_face(e,v,.18,bbox=(120,20,200,100),reasons=['закрытые глаза'])
    if case=='empty':
        f.embedding=np.empty(0,np.float32);f.analysis_skipped=True
    if case=='small':
        f.bbox=(120,20,130,30)
    faces=[f]
    details[id(f)]=(None,'',float('inf'),None,None,'weak')
    if case=='occupied':
        other=make_face(e,v1,bbox=(20,20,100,100))
        faces.append(other);details[id(other)]=('A','A',0.,None,None,None)
    if case=='duplicate':
        other=make_face(e,v,.18,bbox=(250,20,330,100))
        faces.append(other);details[id(other)]=(None,'',float('inf'),None,None,'weak')
    a=e.ImageAnalysis(tmp_path/'target.jpg',faces,image_size=(400,300))
    a.path.write_bytes(b'target')
    aa.append(a)
    # Old face 40 degrees: equal distance to A(5 degrees) and B(75 degrees).
    names=['A','B']; galleries=[np.stack([v1,v2]),np.stack([vector(75 if case=='rival' else 140)])]
    if case=='stale':
        aa[1].source_stamp=e.file_stamp(aa[1].path)
        aa[1].path.write_bytes(b'changed source')
    return aa,details,anchors,names,galleries,f


@pytest.mark.parametrize('case,attempt,success',[
    ('valid',True,True),('far',False,False),('empty',False,False),
    ('small',False,False),('single_anchor',False,False),('same_photo',False,False),
    ('rival',False,False),('occupied',False,False),('duplicate',False,False),
    ('stale',False,False),('wrong',True,False),('weak_new',True,False),
    ('no_improvement',True,False),('no_second_support',True,False),
])
def test_gallery_only_retry(engine_module,monkeypatch,tmp_path,case,attempt,success):
    e=engine_module
    aa,details,anchors,names,galleries,f=gallery_scene(e,tmp_path,case)
    if case=='no_improvement':
        # Distances to nearest anchor are outside normal acceptance, but still
        # within the proposal slack. Fresh match improves neither sufficiently.
        f.embedding=vector(62)
    if case=='no_second_support':
        # Gallery's nearest sample supports new result, but another independent
        # original observation does not. This must not be a one-sample recovery.
        aa[1].faces[0].embedding=vector(-50)
        f.embedding=vector(-20)
    r=e.ChildFaceFinder(e.Settings(search_depth='maximum'))
    r.engine.detector=object()
    calls=[]; logs=[];r.log=logs.append
    def observations(jobs,*args,**kw):
        for path,group in jobs.items():
            calls.extend(group)
            assert all(row[2][4]=='галерея' for row in group)
            angle={'wrong':140,'no_improvement':61,'no_second_support':20}.get(case,0)
            new=make_face(e,vector(angle),.3 if case=='weak_new' else .9,bbox=f.bbox,reasons=['нерезкое лицо'])
            new.preference_score=.6
            yield path,group,e.file_stamp(path),[(new,None)]*len(group)
    monkeypatch.setattr(r,'_local_observations',observations)
    result=r._retry_discovery_faces(aa,details,names,galleries,anchors,tmp_path)
    assert bool(calls)==attempt and bool(result)==success
    if success:
        assert details[id(f)][0]=='A' and f.source=='discover-local'
        assert f.quality_reasons==['закрытые глаза','нерезкое лицо']
        assert f.preference_score==.6 and id(f) not in anchors
        assert any('определено=1; галерея=1' in x for x in logs)
    else:
        assert details[id(f)][0] is None


@pytest.mark.parametrize('has_embedding,valid_time',[(True,True),(False,True),(True,False)])
def test_one_anchor_pair_only_with_embedding_and_time(engine_module,monkeypatch,tmp_path,has_embedding,valid_time):
    e=engine_module
    aa=setup_scene(tmp_path,'one_anchor',make=lambda v,s,b:make_face(e,v,s,bbox=b))
    # Only one other common anchor exists in middle frame. Pair geometry can
    # propose recovery; gallery-only remains possible without metadata.
    f=aa[1].faces[0];f.det_score=.18
    if not has_embedding:
        f.embedding=np.empty(0,np.float32);f.analysis_skipped=True
    if not valid_time:
        Image.new('RGB',(16,16)).save(aa[1].path)
    names=['A','B','C'];galleries=[np.stack([vector(0)]),np.stack([aa[0].faces[1].embedding]),np.stack([aa[0].faces[2].embedding])]
    details={};anchors=set()
    for a in aa:
        for face,name in zip(a.faces,names):
            details[id(face)]=(None,'',float('inf'),None,None,'weak') if face is f else (name,name,0.,None,None,None)
            if face is not f:anchors.add(id(face))
    r=e.ChildFaceFinder(e.Settings(search_depth='maximum'));r.engine.detector=object()
    modes=[]
    def observations(jobs,*args,**kw):
        for path,group in jobs.items():
            modes.extend(row[2][4] for row in group)
            yield path,group,e.file_stamp(path),[(make_face(e,vector(0),bbox=f.bbox),None)]*len(group)
    monkeypatch.setattr(r,'_local_observations',observations)
    result=r._retry_discovery_faces(aa,details,names,galleries,anchors,tmp_path)
    assert bool(result)==has_embedding
    assert modes==(['пара' if valid_time else 'галерея'] if has_embedding else [])


def test_pair_does_not_override_other_identity(tmp_path):
    aa=setup_scene(tmp_path,'one_anchor')
    assignments={};anchors=set()
    for i,a in enumerate(aa):
        for j,f in enumerate(a.faces):
            assignments[id(f)]=('D' if i==1 and j==0 else 'ABC'[j]);anchors.add(id(f))
    slots=list(context_slots(aa,assignments,anchors,lambda:None,max_gap_seconds=12,max_filename_gap=5,diagnostics=defaultdict(int),pairs=True))
    assert not slots
