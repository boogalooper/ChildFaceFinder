import csv
from collections import Counter
from functools import partial
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from analysis_cache import AnalysisCache, file_stamp, pack
from clustering_compare import (SUFFIX, compare, matching_profiles, pair_agreement,
                                read_analyses, readonly_db, save_report)
from experimental_clustering import average_groups
from identity_catalog import assign_identities
from test_identity_catalog import angled


def observations(angles, photos=None):
    if photos is None: photos = list(range(len(angles)))
    return [dict(name=None, vectors=[angled(x).embedding], photos={p}, members=[i])
            for i,(x,p) in enumerate(zip(angles,photos))]


def group(angles, photos=None, *, adaptive=False):
    return average_groups(observations(angles,photos),.45,.32,.04,lambda:None,lambda _:None,adaptive=adaptive)


@pytest.mark.parametrize('adaptive',[False,True])
def test_exact_average_link_can_merge_views(adaptive):
    result=group([-5,0,5,10,15,45,46,48,50,53],adaptive=adaptive)
    assert len(result)==1
    assert len(result[0]['members'])==10


@pytest.mark.parametrize('adaptive',[False,True])
def test_never_merge_cooccurring_people(adaptive):
    result=group([0,5,10,15,20,25],photos=[1,2,3,1,2,3],adaptive=adaptive)
    for g in result:
        assert len(g['members'])==len(g['photos'])
    assert len(result)>=2


@pytest.mark.parametrize('adaptive',[False,True])
def test_outer_envelope_blocks_chaining(adaptive):
    result=group([0,5,10,35,40,45,70,75,80],adaptive=adaptive)
    assert len(result)>=2
    for g in result:
        v=np.stack(g['vectors'])
        assert (1-v@v.T).max()<=.45*1.5+1e-6


def test_singletons_need_strict_match():
    assert len(group([0,50]))==2
    assert len(group([0,20]))==1


def test_conflicting_alternatives_do_not_assign_middle_observation():
    result=group([0,-35,35],photos=[0,1,1])
    assert len(result)==3


def test_named_groups_not_allowed():
    gs=observations([0,20]); gs[0]['name']='old'
    with pytest.raises(ValueError):
        average_groups(gs,.45,.32,.04,lambda:None,lambda _:None)


def test_empty_input():
    assert group([])==[]


def test_experimental_guard(tmp_path):
    with pytest.raises(ValueError):
        assign_identities([],tmp_path,.45,.04,lambda:None,group_builder=average_groups)


def test_dry_run_ignores_catalog_and_exports(tmp_path):
    folder=tmp_path/'shoot';folder.mkdir()
    catalog=folder/'ChildFaceFinder_people.json';catalog.write_bytes(b'old invalid catalogue')
    analyses=[SimpleNamespace(path=folder/f'{i}.jpg',faces=[angled(x)]) for i,x in enumerate([0,10,30,40,80,85])]
    options=dict(threshold=.45,margin=.04,min_face_px=45,blur_threshold=45)
    result=compare(analyses,folder,**options,cancel=lambda:None,log=lambda _:None)
    assert len(result[3])==3
    assert catalog.read_bytes()==b'old invalid catalogue'
    assert [p.name for p in folder.iterdir()]==[catalog.name]
    out=save_report(folder,'key'+SUFFIX,options,result,[],root=tmp_path/'reports')
    assert sorted(p.name for p in out.iterdir())==['assignments.csv','groups.csv','report.txt']
    with (out/'assignments.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f,delimiter=';'))
    assert len(rows)==len(analyses) and 'Adaptive Average-link ID' in rows[0]
    assert 'разметки' in (out/'report.txt').read_text(encoding='utf-8-sig').lower() or 'разметка' in (out/'report.txt').read_text(encoding='utf-8-sig').lower()


def test_baseline_dry_run_matches_normal_without_context(tmp_path):
    a=[SimpleNamespace(path=tmp_path/f'{i}.jpg',faces=[angled(x)]) for i,x in enumerate([0,5,10,45,46,48,90])]
    args=(a,tmp_path,.45,.04,lambda:None)
    result=assign_identities(*args,refine_series=False)
    dry=assign_identities(*args,refine_series=False,dry_run=True)
    assert result[0]==dry[0] and result[2]==dry[2]


def test_readonly_cache_and_profiles(tmp_path,engine_module):
    path=tmp_path/'cache.sqlite3'
    a,b=tmp_path/'a.jpg',tmp_path/'b.jpg'; a.write_bytes(b'a');b.write_bytes(b'b')
    key='a'*64+SUFFIX
    other='b'*64+SUFFIX
    cache=AnalysisCache(path,key,lambda _:None)
    for p in [a,b]:
        val=engine_module.ImageAnalysis(p,[engine_module.FaceRecord(np.array([1.,0.]),(0,0,100,100),(0.,0.,100.,100.),.9)])
        cache.put(p,file_stamp(p),'pixels',val)
    cache.key=other;cache.put(a,file_stamp(a),'pixels',val)
    cache.key='c'*64;cache.put(b,file_stamp(b),'pixels',val)
    cache.close()
    before=path.read_bytes()
    with readonly_db(path) as db:
        counts,stamps=matching_profiles(db,[a,b],lambda:None)
        assert counts=={key:2,other:1}
        values=read_analyses(db,[a,b],stamps,key,engine_module.ImageAnalysis,engine_module.FaceRecord,lambda:None)
        assert len(values)==2 and values[0].path==a
        with pytest.raises(sqlite3.OperationalError): db.execute('DELETE FROM analyses')
        with pytest.raises(ValueError): read_analyses(db,[a,b],stamps,other,engine_module.ImageAnalysis,engine_module.FaceRecord,lambda:None)
        with pytest.raises(ValueError): read_analyses(db,[a,b],stamps,'c'*64,engine_module.ImageAnalysis,engine_module.FaceRecord,lambda:None)
        b.write_bytes(b'changed')
        assert matching_profiles(db,[a,b],lambda:None)[0]=={key:1,other:1}
        with pytest.raises(ValueError): read_analyses(db,[a,b],stamps,key,engine_module.ImageAnalysis,engine_module.FaceRecord,lambda:None)
    db.close()
    assert path.read_bytes()==before


def test_readonly_missing_cache_no_creation(tmp_path):
    path=tmp_path/'missing.sqlite3'
    with pytest.raises(ValueError): readonly_db(path)
    assert not path.exists()


def test_pair_agreement_ignores_id_names_and_unassigned():
    assert pair_agreement(['a','a','b','b',''],['z','z','x','x','y'])==(4,2,0,0)
    assert pair_agreement(['a','a','b','b'],['x','x','x','x'])==(4,2,0,4)
    assert pair_agreement(['a','a','b','b'],['x','y','z','z'])==(4,1,1,0)


def test_comparison_respects_cancel(tmp_path):
    def cancel(): raise RuntimeError('cancel')
    with pytest.raises(RuntimeError,match='cancel'): compare([],tmp_path,threshold=.45,margin=.04,min_face_px=45,blur_threshold=45,cancel=cancel,log=lambda _:None)
    assert not list(tmp_path.iterdir())


def test_adaptive_limit_is_not_just_an_alias():
    # Two groups with internally diverse views and constant cross distance .425.
    # Fixed average-link rejects; the measured spread raises the adaptive limit.
    c1=np.eye(8,dtype=np.float32)[0]
    c2=.71875*c1+np.sqrt(1-.71875**2)*np.eye(8,dtype=np.float32)[1]
    gs=[]
    for i,c in enumerate([c1]*3+[c2]*3):
        v=np.sqrt(.8)*c+np.sqrt(.2)*np.eye(8,dtype=np.float32)[i+2]
        gs.append(dict(name=None,vectors=[v],photos={i},members=[i]))
    args=(gs,.45,.32,.04,lambda:None,lambda _:None)
    assert len(average_groups(*args,adaptive=False))==2
    assert len(average_groups(*args,adaptive=True))==1


def test_maximum_anchor_limit(monkeypatch):
    import experimental_clustering as ec
    monkeypatch.setattr(ec,'MAX_ANCHORS',1)
    with pytest.raises(ValueError,match='максимум'):
        group([0,5])
