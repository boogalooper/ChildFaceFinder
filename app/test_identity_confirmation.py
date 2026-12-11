"""Conservative group confirmation is separate from identity assignment."""
import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from identity_confirmation import audit_groups
from identity_catalog import assign_identities
from test_identity_catalog import angled
from test_production_clustering import analyse


def audit(specs, *, threshold=.45, margin=.04):
    groups, entries, logs = [], [], []
    for name, angles, photos in specs:
        members = []
        for a,p in zip(angles, photos):
            f = angled(a)
            f.pose = (0.,0.,0.)
            members.append(len(entries))
            entries.append((p,f))
        groups.append({'name':name, 'members':members, 'photos':set(photos),
                       'vectors':[entries[i][1].embedding for i in members]})
    status, reasons = audit_groups(groups, entries, threshold, margin, lambda:None, logs.append)
    return status, reasons, logs


@pytest.mark.parametrize('angles', [[0,0,0], [0,15,30], [-25,0,25,30]])
def test_coherent_group_needs_no_pose_diversity(angles):
    s,r,logs = audit([('A',angles,range(len(angles)))])
    assert s == {'A':'confirmed'} and not r
    assert any('разброс ракурсов=pitch=0.0/yaw=0.0/roll=0.0' in x for x in logs)


def test_outlying_anchor_never_confirms_group():
    s,r,_ = audit([('A',[0,4,8,90],range(4))])
    assert s['A']=='unconfirmed'
    assert 'двумя другими кадрами' in r['A']


def test_two_disconnected_modes_fail_core_coverage():
    s,r,_ = audit([('A',[0,0,0,60,60,60],range(6))])
    assert s['A']=='unconfirmed'
    assert 'согласованность ядра' in r['A']
    assert 'двумя другими' not in r['A']


def test_repeated_rival_evidence_demotes_group():
    s,r,_=audit([('A',[0,4,8],[0,1,2]),('B',[6,10],[3,4])])
    assert s=={'A':'unconfirmed','B':'rare'}
    assert 'конкурирующая группа' in r['A'] and 'B (' in r['A']


def test_one_clearly_better_rival_is_enough():
    s,r,_=audit([('A',[0,5,50],[0,1,2]),('B',[50,55],[3,4])])
    assert s['A']=='unconfirmed' and 'лучше=1' in r['A']


def test_one_merely_comparable_rival_is_diagnostic():
    s,r,logs=audit([('A',[0,0,20],[0,1,2]),('B',[35,35],[3,4])])
    assert s['A']=='confirmed' and 'A' not in r
    assert any('конкурирующих подтверждений=1' in x for x in logs)


def test_same_photo_conflict_excludes_rival():
    s,r,_=audit([('A',[0,4,8],[0,1,2]),('B',[1,5,9],[0,1,2])])
    assert s=={'A':'confirmed','B':'confirmed'} and not r


def test_single_rival_anchor_cannot_demote_group():
    s,r,_=audit([('A',[0,4,8],[0,1,2]),('B',[5],[3])])
    assert s=={'A':'confirmed','B':'unconfirmed'}


def test_same_photo_cannot_supply_three_independent_anchors():
    s,r,_=audit([('A',[0,0,0,0],[0,1,2,2])])
    assert s['A']=='unconfirmed' and 'повтор опорного кадра' in r['A']


def test_historical_vectors_do_not_count_as_current_evidence():
    g={'name':'A','members':[], 'photos':set(), 'vectors':list(np.eye(3))}
    s,r=audit_groups([g],[],.45,.04,lambda:None,lambda _:None)
    assert s['A']=='unconfirmed'


def test_demotion_preserves_group_and_does_not_relax_weak_support(tmp_path, monkeypatch):
    import identity_confirmation
    actual=identity_confirmation.audit_groups
    def demote(*args):
        s,r=actual(*args)
        for k in s:
            if s[k]=='confirmed':
                s[k]='unconfirmed';r[k]='проверка тестовой группы'
        return s,r
    monkeypatch.setattr(identity_confirmation,'audit_groups',demote)
    aa=analyse(tmp_path,[0,10,20,70],[.9,.9,.9,.5]);s={};r={};details={}
    names,_,ids=assign_identities(aa,tmp_path,.45,.04,lambda:None,production_average=True,
                                status_out=s,status_reasons_out=r,details=details,refine_series=False)
    assert len(names)==1 and s[names[0]]=='unconfirmed'
    assert len(ids)==3 and id(aa[-1].faces[0]) not in ids
    assert 'мало исходных опорных кадров' in details[id(aa[-1].faces[0])][5]
    catalog=json.loads((tmp_path/'ChildFaceFinder_people.json').read_text())['people'][0]
    assert catalog['status_reason']==r[names[0]] and catalog['anchor_photos']==3


def test_demoted_group_excluded_from_all_automatic_output(engine_module, monkeypatch, tmp_path):
    from workflow import WorkflowOptions
    from metadata_writer import IPTC_NS, DC_NS, REVIEW_KEYWORD, XMP_NS
    from test_workflow import values
    import identity_confirmation
    actual=identity_confirmation.audit_groups
    def demote(*args):
        s,r=actual(*args)
        for k in s:
            s[k]='unconfirmed';r[k]='конкурирующая группа'
        return s,r
    monkeypatch.setattr(identity_confirmation,'audit_groups',demote)
    e=engine_module;shoot=tmp_path/'shoot';shoot.mkdir();dest=tmp_path/'dest';out=tmp_path/'out.csv'
    aa=[]
    for i in range(3):
        p=shoot/f'IMG_{i:04d}.CR2';p.write_bytes(b'photo')
        f=e.FaceRecord(np.array([1.,0.],dtype=np.float32),(0,0,100,100),(0,0,100,100),.95,
                        quality_reasons=[],blur_score=100.,pose=(0.,0.,0.))
        aa.append(e.ImageAnalysis(p,[f]))
    wf=WorkflowOptions(scenario='discover',output='csv',destination=dest,xmp_enabled=True,write_people=True,best_frames=True)
    runner=e.ChildFaceFinder(e.Settings(workflow=wf,search_depth='fast',preference_mode='off'))
    runner.engine.initialize=lambda:None
    monkeypatch.setattr(e,'iter_candidate_files',lambda *args:[a.path for a in aa])
    monkeypatch.setattr(e,'cleanup_stale_temp_dirs',lambda:([],[]))
    runner._pipeline=lambda *args,**kw:aa
    summary=runner.run(None,shoot,out)
    assert summary.found_people==0 and summary.unconfirmed_people==1
    assert summary.identified_faces==3 and summary.matched_pairs==0 and summary.provisional_faces==3
    assert summary.best_series_count==0
    with summary.provisional_csv.open(encoding='utf-8-sig') as file:
        rows=list(csv.reader(file,delimiter=';'))
    assert len(rows)==4 and all('конкурирующая группа' in row[1] for row in rows[1:])
    for a in aa:
        x=a.path.with_suffix('.xmp')
        assert values(x,IPTC_NS,'PersonInImage')==['Неподтверждённое_Лицо_0001']
        assert REVIEW_KEYWORD in values(x,DC_NS,'subject') and not values(x,XMP_NS,'Label')
