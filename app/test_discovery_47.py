"""Temporal evidence must never merge co-occurring/saved IDs or create new ones."""
from collections import defaultdict
from types import SimpleNamespace
import json

import numpy as np
import pytest
from PIL import Image

from identity_catalog import assign_identities, _gallery
from discovery_context import merge_context_groups, context_slots
from test_local_retry import make_face


def vector(angle):
    rad=np.deg2rad(angle)
    return np.array([np.cos(rad),np.sin(rad),0.,0.],np.float32)


def setup_scene(tmp_path,case='valid',make=None):
    make=make or (lambda v,s,b:SimpleNamespace(embedding=v,det_score=s,bbox=b,blur_score=100.,quality_reasons=[]))
    anchors=[np.array([0.,0.,1.,0.],np.float32),np.array([0.,0.,0.,1.],np.float32)]
    analyses=[]
    for i,num in enumerate([1,3,5]):
        p=tmp_path/f'IMG_{num:04}.jpg'
        exif=Image.Exif()
        if case!='no_time' or i!=1:
            exif[36867]='2026:12:04 12:00:00' if case!='time_gap' or i!=2 else '2026:12:04 12:05:00'
        Image.new('RGB',(16,16)).save(p,exif=exif)
        target=make(vector(50 if i==1 else 0),.9,(20,20,100,100))
        if case=='position' and i==1: target.bbox=(20,180,100,260)
        faces=[target]+[make(v,.9,(180+j*150,20,260+j*150,100)) for j,v in enumerate(anchors)]
        if case=='one_anchor' and i==1: faces.pop()
        if case=='duplicate' and i==1: faces.append(make(vector(120),.1,target.bbox))
        analyses.append(SimpleNamespace(path=p,faces=faces,image_size=(600,400)))
    return analyses


@pytest.mark.parametrize('case,expected',[('valid',True),('position',False),('one_anchor',False),('duplicate',False),('no_time',False),('time_gap',False)])
def test_catalog_context_merge(tmp_path,case,expected):
    aa=setup_scene(tmp_path,case)
    logs=[]
    names,_,ids=assign_identities(aa,tmp_path,.45,.04,lambda:None,contextual=True,log=logs.append)
    assert (ids[id(aa[0].faces[0])]==ids[id(aa[1].faces[0])])==expected
    assert any('Контекстное объединение ID: объединено='+str(int(expected)) in s for s in logs)
    assert all(len({ids[id(f)] for f in a.faces if id(f) in ids})==sum(id(f) in ids for f in a.faces) for a in aa)


@pytest.mark.parametrize('case',['saved','cooccurrence','outlier','rival'])
def test_context_merge_protects_groups(tmp_path,case):
    aa=setup_scene(tmp_path)
    entries=[(a.path,f) for a in aa for f in a.faces]
    groups=[]
    for indices in ([0,6],[3],[1,4,7],[2,5,8]):
        vectors=[entries[i][1].embedding for i in indices]
        groups.append(dict(name=None,photos={entries[i][0] for i in indices},members=list(indices),vectors=vectors,gallery=_gallery(vectors)))
    if case=='saved':groups[0]['name']='A';groups[1]['name']='B'
    if case=='cooccurrence':groups[1]['photos'].add(aa[0].path)
    if case=='outlier':groups[1]['vectors'].append(vector(110));groups[1]['gallery']=_gallery(groups[1]['vectors'])
    if case=='rival':groups.append(dict(name='R',photos=set(),members=[],vectors=[vector(49)],gallery=np.stack([vector(49)])))
    n=len(groups)
    assert len(merge_context_groups(groups,entries,aa,.45,.04,lambda:None,lambda _:None,
                          gallery_builder=_gallery,max_gap_seconds=12,max_filename_gap=5))==n

@pytest.mark.parametrize('case,success,attempt',[('valid',True,True),('wrong',False,True),('weak_new',False,True),('shifted',False,True),('old_conflict',False,False),('no_time',False,False),('small',False,False),('occupied',False,False)])
def test_addressed_discovery_retry(engine_module,monkeypatch,tmp_path,case,success,attempt):
    e=engine_module
    aa=setup_scene(tmp_path,'no_time' if case=='no_time' else 'valid',make=lambda v,s,b:make_face(e,v,s,bbox=b))
    f=aa[1].faces[0]
    f.embedding=np.empty(0,np.float32);f.analysis_skipped=True;f.det_score=.18
    f.quality_reasons=['закрытые глаза']
    if case=='old_conflict':f.embedding=vector(100);f.analysis_skipped=False
    if case=='small':f.bbox=(20,20,40,40)
    r=e.ChildFaceFinder(e.Settings(search_depth='maximum'))
    r.engine.detector=object()
    names=['A','B','C','D'];galleries=[np.stack([vector(0)]),np.stack([aa[0].faces[1].embedding]),np.stack([aa[0].faces[2].embedding]),np.stack([vector(100)])]
    details={};anchors=set()
    for a in aa:
        for face,name in zip(a.faces,names):
            if face is f and case!='occupied':details[id(face)]=(None,'',float('inf'),None,None,'weak')
            else:details[id(face)]=(name,name,0.,None,None,None);anchors.add(id(face))
    calls=[]
    def observations(jobs,*args,**kw):
        assert kw==dict(score=True,cache_kind=':discover-local-v1')
        for path,group in jobs.items():
            calls.extend(group)
            new=make_face(e,vector(100 if case=='wrong' else 0),.3 if case=='weak_new' else .9,
                          bbox=(100,150,180,230) if case=='shifted' else f.bbox,reasons=['нерезкое лицо'])
            new.preference_score=.6
            yield path,group,e.file_stamp(path),[(new,None)]
    monkeypatch.setattr(r,'_local_observations',observations)
    result=r._retry_discovery_faces(aa,details,names,galleries,anchors,tmp_path)
    assert bool(result)==success and bool(calls)==attempt
    if success:
        assert details[id(f)][0]=='A' and f.source=='discover-local' and not f.analysis_skipped
        assert f.quality_reasons==['закрытые глаза','нерезкое лицо'] and f.preference_score==.6
        assert id(f) not in anchors


def test_retry_called_before_catalog_write(tmp_path):
    aa=setup_scene(tmp_path)
    target=aa[1].faces[0]
    target.det_score=.18
    calls=[]
    def retry(analyses,details,names,galleries,anchors):
        assert not (tmp_path/'ChildFaceFinder_people.json').exists()
        assert details[id(target)][0] is None and id(target) not in anchors
        name=details[id(aa[0].faces[0])][0]
        details[id(target)]=(name,name,.1,None,None,None)
        calls.append(name)
    names,_,ids=assign_identities(aa,tmp_path,.45,.04,lambda:None,contextual=True,retry=retry)
    assert calls==[ids[id(target)]]
    saved=json.loads((tmp_path/'ChildFaceFinder_people.json').read_text())
    assert len(saved['people'])==3
    assert len(next(p for p in saved['people'] if p['id']==calls[0])['embeddings'])==1
