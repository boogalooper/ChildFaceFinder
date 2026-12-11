"""Robust discovery must improve coherent fragments without forcing merges."""
from types import SimpleNamespace
import json

import numpy as np
import pytest

from identity_catalog import _gallery, assign_identities
from identity_refinement import merge_fragments
from robust_clustering import core_vectors, merge_robust, pair_evidence
from test_discovery_46 import groups
from test_identity_catalog import angled


def robust(items, threshold=.45, margin=.04, log=lambda _: None, cancel=lambda: None):
    strict=min(.32,max(.02,threshold-max(.04,margin)))
    return merge_robust(items,threshold,strict,margin,cancel,log,gallery_builder=_gallery)


def test_robust_merges_fragments_rejected_by_complete_link():
    a,b=[-5,0,5,10,15],[45,46,48,50,53]
    assert len(merge_fragments(groups(a,b),.45,.32,.04,lambda:None,lambda _:None,gallery_builder=_gallery))==2
    result=robust(groups(a,b))
    assert len(result)==1 and len(result[0]['members'])==10
    d=1-np.stack(result[0]['vectors'])@np.stack(result[0]['vectors']).T
    assert .45 < d.max() <= .5625+1e-6


@pytest.mark.parametrize('change', ['cooccurrence','saved','far_tail','weak_support','singleton_pair','duplicate_views'])
def test_robust_rejects_unsafe_pairs(change):
    a,b=[-5,0,5,10,15],[45,46,48,50,53]
    if change=='far_tail': b=[45,46,48,50,65]
    if change=='weak_support': a,b=[-20,-18,-16,10],[35,54,55,56]
    if change=='singleton_pair': a,b=[0],[48]
    if change=='duplicate_views': a,b=[0,1,2],[48]
    items=groups(a,b)
    if change=='cooccurrence': items[1]['photos'].add(next(iter(items[0]['photos'])))
    if change=='saved': items[0]['name']='A'
    assert len(robust(items))==2


def test_singleton_can_join_multiple_different_views():
    result=robust(groups([0,5,10,20,30],[48]))
    assert len(result)==1 and len(result[0]['members'])==6


def test_robust_does_not_chain_beyond_outer_envelope():
    result=robust(groups([0,5,10],[30,35,40],[60,65,70]))
    assert len(result)>=2
    for g in result:
        v=np.stack(g['vectors'])
        assert (1-v@v.T).max() <= .5625+1e-6


def test_competing_group_in_same_photo_blocks_ambiguous_merge():
    items=groups([0,5,10],[40,45,50],[-40,-45,-50])
    # The outer groups are known to be different people.
    items[1]['photos'].add(next(iter(items[2]['photos'])))
    # Move the middle group to the midpoint of the two competitors.
    items[0]['vectors']=[angled(x).embedding for x in (-5,0,5)]
    items[0]['gallery']=_gallery(items[0]['vectors'])
    assert len(robust(items))==3


def test_saved_competitor_prevents_new_merge():
    items=groups([0,5,10],[40,45,50],[8,12,16])
    items[2]['name']='saved'
    assert len(robust(items))==3


def test_compatible_rivals_can_merge_in_multiple_rounds():
    logs=[]
    result=robust(groups([0,5],[20,25],[40,45]),log=logs.append)
    assert len(result)==1
    assert 'раундов=2' in logs[-1]


def test_core_removes_only_bounded_tail_and_starts_at_medoid():
    v=[angled(60).embedding]+[angled(x).embedding for x in (0,1,2,3,4,5,6,7,8)]
    core=core_vectors(v,.32)
    assert len(core)==9 and not np.any(np.all(core==v[0],axis=1))
    assert np.dot(core[0],angled(8).embedding)>.99
    assert len(core_vectors(v[:9],.32))==9


def test_threshold_still_controls_robust_coverage():
    assert len(robust(groups([-5,0,5,10,15],[45,46,48,50,53]),threshold=.30))==2


def test_strong_support_needs_both_sides():
    # One shared central vector cannot justify merging the two groups.
    a,b=groups([0,1,2,3,4],[0,62,63,64,65])
    ev=pair_evidence(a,b,.45,.32,.04,lambda:None)
    assert not ev.accepted


def test_catalog_integration_uses_robust_pass_and_redistributes_weak_faces(tmp_path):
    angles=[-5,0,5,10,15,45,46,48,50,53]
    faces=[angled(x) for x in angles]+[angled(52,detector=.5)]
    analyses=[SimpleNamespace(path=tmp_path/f'{i:03}.jpg',faces=[f]) for i,f in enumerate(faces)]
    logs=[]; galleries={}
    names,_,ids=assign_identities(analyses,tmp_path,.45,.04,lambda:None,log=logs.append,galleries_out=galleries)
    assert len(names)==1 and len(ids)==len(faces)
    assert 'объединено=1' in next(x for x in logs if x.startswith('Устойчивое объединение ID:'))
    catalog=json.loads((tmp_path/'ChildFaceFinder_people.json').read_text())
    assert catalog['version']==2 and len(catalog['people'])==1 and len(galleries[names[0]])<=8
    (tmp_path/'ChildFaceFinder_people.json').unlink()
    second=assign_identities(list(reversed(analyses)),tmp_path,.45,.04,lambda:None)[2]
    assert ids==second


def test_robust_cancel_during_comparisons():
    def cancel():
        raise RuntimeError('cancel')
    with pytest.raises(RuntimeError,match='cancel'):
        robust(groups([0,5],[40,45]),cancel=cancel)


def test_angular_screen_keeps_all_pairs_with_any_close_observation():
    from robust_clustering import _near_pairs
    rng=np.random.default_rng(42)
    mats=[]
    for i in range(24):
        v=rng.normal(size=(1+i%9,8))
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        mats.append(v.astype(np.float32))
    for threshold in (.15,.45,.8):
        possible=set(_near_pairs(mats,threshold,lambda:None))
        exact={(i,j) for i,a in enumerate(mats) for j,b in enumerate(mats) if j>i and (1-a@b.T).min()<=threshold+1e-6}
        assert exact <= possible


def test_angular_screen_handles_zero_centroid():
    from robust_clustering import _near_pairs
    mats=[np.array([[1.,0.],[-1.,0.]]),np.array([[-1.,0.]]),np.array([[0.,1.]])]
    assert (0,1) in set(_near_pairs(mats,.45,lambda:None))


def test_angular_screen_filters_separated_groups():
    from robust_clustering import _near_pairs
    mats=[row[None,:] for row in np.eye(256,dtype=np.float32)]
    assert list(_near_pairs(mats,.45,lambda:None))==[]


def test_twenty_synthetic_people_two_view_clusters_each(tmp_path):
    # Artificial orthogonal identity planes, not a real-world accuracy test.
    angles=(-5,0,5,10,15,45,46,48,50,53)
    photos=[]; expected={}
    for i,angle in enumerate(angles):
        faces=[]
        for person in range(20):
            v=angled(angle).embedding
            f=angled(angle)
            f.embedding=np.zeros(40,dtype=np.float32)
            f.embedding[2*person:2*person+2]=v
            f.bbox=(120*person,0,120*person+100,100)
            expected[id(f)]=person
            faces.append(f)
        photos.append(SimpleNamespace(path=tmp_path/f'{i:03}.jpg',faces=faces))
    logs=[]
    names,_,ids=assign_identities(photos,tmp_path,.45,.04,lambda:None,log=logs.append)
    assert len(names)==20 and len(ids)==len(expected)
    for name in names:
        assert len({expected[k] for k,n in ids.items() if n==name})==1
    assert 'объединено=20' in next(x for x in logs if x.startswith('Устойчивое объединение ID:'))
