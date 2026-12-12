"""Production Average-link, provisional status and conservative output."""
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from experimental_clustering import average_groups, production_groups
from identity_catalog import assign_identities
from test_identity_catalog import angled
from test_clustering_compare import observations
from workflow import WorkflowOptions
from metadata_writer import XmpMetadataWriter, DC_NS, IPTC_NS, LR_NS, XMP_NS, REVIEW_KEYWORD, REVIEW_HIERARCHY
from test_workflow import values


def analyse(tmp, angles, detectors=None):
    return [SimpleNamespace(path=tmp/f'{i}.cr2', faces=[angled(a, detector=d)])
            for i,(a,d) in enumerate(zip(angles, detectors or [.9]*len(angles)))]


def test_production_uses_same_fixed_algorithm(tmp_path):
    aa=analyse(tmp_path, [-5,0,5,10,15,45,46,48,50,53,150,155,160])
    args=(aa,tmp_path,.45,.04,lambda:None)
    expected=assign_identities(*args, dry_run=True, group_builder=average_groups, refine_series=False)
    actual=assign_identities(*args, production_average=True, refine_series=False)
    assert expected[0]==actual[0] and expected[2]==actual[2]


def test_saved_names_never_merge():
    gs=observations([0,5,10,12])
    gs[0]['name']='A'; gs[1]['name']='B'
    result=production_groups(gs,.45,.32,.04,lambda:None,lambda _:None)
    assert sorted(g['name'] for g in result if g['name'])==['A','B']
    assert not any({0,1} <= set(g['members']) for g in result)


def test_saved_gallery_keeps_identity(tmp_path):
    aa=analyse(tmp_path,[0,5,10,120,125,240])
    a={};b={}
    args=(aa,tmp_path,.45,.04,lambda:None)
    first=assign_identities(*args,production_average=True,status_out=a,refine_series=False)
    second=assign_identities(*args,production_average=True,status_out=b,refine_series=False)
    assert first[2]==second[2]
    assert a==b
    assert sorted(a.values())==['confirmed','rare','unconfirmed']


def test_saved_status_cannot_promote_single_photo(tmp_path):
    path=tmp_path/'ChildFaceFinder_people.json'
    path.write_text(json.dumps({'version':2,'people':[{'id':'Лицо_0001','embeddings':[[1.,0.]],'status':'confirmed','anchor_photos':99}]}))
    status={}
    _,_,ids=assign_identities(analyse(tmp_path,[0]),tmp_path,.45,.04,lambda:None,
                              production_average=True,status_out=status,refine_series=False)
    assert set(ids.values())=={'Лицо_0001'}
    assert status['Лицо_0001']=='unconfirmed'


def test_weak_assignments_do_not_inflate_status(tmp_path):
    aa=analyse(tmp_path,[0,120,125,5,10,130],[.9,.9,.9,.5,.5,.5])
    status={}
    _,_,ids=assign_identities(aa,tmp_path,.45,.04,lambda:None,production_average=True,status_out=status,refine_series=False)
    assert len(ids)==6
    assert status[ids[id(aa[0].faces[0])]]=='unconfirmed'
    assert status[ids[id(aa[1].faces[0])]]=='rare'


@pytest.mark.parametrize('angle,accepted',[(60,True),(70,False)])
def test_confirmed_weak_face_needs_two_original_supports(tmp_path,angle,accepted):
    aa=analyse(tmp_path,[0,10,20,angle],[.9,.9,.9,.5]);status={};details={}
    _,_,ids=assign_identities(aa,tmp_path,.45,.04,lambda:None,production_average=True,status_out=status,
                               refine_series=False,details=details)
    assert list(status.values())==['confirmed']
    assert (id(aa[-1].faces[0]) in ids)==accepted
    if not accepted:
        assert 'мало исходных опорных кадров' in details[id(aa[-1].faces[0])][5]


def test_partition_and_safe_large_component_fallback(monkeypatch):
    import experimental_clustering as module
    gs=observations([0,5,10,120,125,130])
    expected=average_groups(gs,.45,.32,.04,lambda:None,lambda _:None)
    monkeypatch.setattr(module,'MAX_ANCHORS',3)
    actual=production_groups(gs,.45,.32,.04,lambda:None,lambda _:None)
    assert [g['members'] for g in actual]==[g['members'] for g in expected]
    logs=[]
    assert production_groups(observations([0,5,10,15]),.45,.32,.04,lambda:None,logs.append) is None
    assert any('резервный алгоритм 4.9' in x for x in logs)


def test_review_marker_is_not_a_person_and_is_synchronized(tmp_path):
    p=tmp_path/'x.cr2';p.write_bytes(b'photo')
    w=XmpMetadataWriter();kw=dict(sync_people=True,legacy_best=False,all_photos=[p])
    tentative='Неподтверждённое_Лицо_0001'
    assert w.export({p:{tentative}},review_photos={p},**kw).written_files==1
    x=p.with_suffix('.xmp')
    assert values(x,IPTC_NS,'PersonInImage')==[tentative]
    assert REVIEW_KEYWORD in values(x,DC_NS,'subject') and REVIEW_HIERARCHY in values(x,LR_NS,'hierarchicalSubject')
    assert w.export({p:{tentative}},review_photos={p},**kw).unchanged_files==1
    assert w.export({p:{'Лицо_0001'}},review_photos=set(),**kw).written_files==1
    assert values(x,IPTC_NS,'PersonInImage')==['Лицо_0001']
    assert values(x,DC_NS,'subject')==['Лицо_0001']
    assert REVIEW_HIERARCHY not in values(x,LR_NS,'hierarchicalSubject')


@pytest.mark.parametrize('output,move',[('csv',False),('folders',False),('folders',True)])
def test_confirmed_and_provisional_output(engine_module,monkeypatch,tmp_path,output,move):
    e=engine_module;shoot=tmp_path/'shoot';shoot.mkdir();dest=tmp_path/'dest';out=tmp_path/'out.csv'
    aa=[]
    for i,ids in enumerate([[0,1],[0],[0],[1],[2],[2]]):
        p=shoot/f'IMG_{i:04d}.CR2';p.write_bytes(b'photo')
        faces=[]
        for j,k in enumerate(ids):
            box=(j*120,0,j*120+100,100)
            faces.append(e.FaceRecord(np.eye(3,dtype=np.float32)[k],box,box,.5 if i==5 else .95,
                                      quality_reasons=[],blur_score=100.,pose=(0.,0.,0.)))
        aa.append(e.ImageAnalysis(p,faces))
    wf=WorkflowOptions(scenario='discover',output=output,destination=dest,transfer='move' if move else 'copy',
                       xmp_enabled=True,write_people=True,best_frames=True)
    runner=e.ChildFaceFinder(e.Settings(workflow=wf,search_depth='fast',preference_mode='off'))
    runner.engine.initialize=lambda:None
    monkeypatch.setattr(e,'iter_candidate_files',lambda *args:[a.path for a in aa])
    monkeypatch.setattr(e,'cleanup_stale_temp_dirs',lambda:([],[]))
    runner._pipeline=lambda *args,**kw:aa
    summary=runner.run(None,shoot,out if output=='csv' else None)
    assert (summary.found_people,summary.rare_people,summary.unconfirmed_people,summary.provisional_faces)==(1,1,1,3)
    assert summary.identified_faces==6 and summary.matched_pairs==3
    assert summary.no_match_photos==3
    if output=='csv':
        with out.open(encoding='utf-8-sig') as file:
            rows=list(csv.reader(file,delimiter=';'))
        assert len(rows)==4 and {row[0] for row in rows[1:]}=={'Лицо_001'}
        with summary.provisional_csv.open(encoding='utf-8-sig') as file:
            rows=list(csv.reader(file,delimiter=';'))
        assert len(rows)==4
    else:
        assert summary.file_copies==3
        assert [p.name for p in dest.iterdir() if p.is_dir()]==['Лицо_001']
    # Provisional-only frames remain available for review.
    for i in [3,4,5]:
        assert aa[i].path.exists()
        x=aa[i].path.with_suffix('.xmp')
        assert REVIEW_KEYWORD in values(x,DC_NS,'subject')
        assert not values(x,XMP_NS,'Label')
        people=values(x,IPTC_NS,'PersonInImage')
        assert len(people)==1 and people[0].startswith('Редкое_' if i==3 else 'Неподтверждённое_')
    x=(dest/'Лицо_001'/aa[0].path.with_suffix('.xmp').name) if move else aa[0].path.with_suffix('.xmp')
    assert set(values(x,IPTC_NS,'PersonInImage'))=={'Лицо_001'}


def test_reference_single_appearance_is_valid_if_explicit(engine_module,monkeypatch,tmp_path):
    e=engine_module; shoot=tmp_path/'shoot';shoot.mkdir();ref=tmp_path/'refs';ref.mkdir()
    photo=shoot/'IMG_0001.CR2';photo.write_bytes(b'photo')
    unknown=shoot/'IMG_0002.CR2';unknown.write_bytes(b'photo')
    def face(v):
        return e.FaceRecord(np.asarray(v,dtype=np.float32),(0,0,100,100),(0,0,100,100),.9,
                            quality_reasons=[],blur_score=100.)
    aa=[e.ImageAnalysis(photo,[face([1,0])]),e.ImageAnalysis(unknown,[face([0,1])])]
    XmpMetadataWriter().export({unknown:{'Неподтверждённое_Лицо_0001'}},sync_people=True,legacy_best=False,review_photos={unknown})
    wf=WorkflowOptions(scenario='references',xmp_enabled=True,write_people=True,best_frames=True)
    r=e.ChildFaceFinder(e.Settings(workflow=wf,search_depth='fast',preference_mode='off'))
    r.engine.initialize=lambda:None
    r._build_references=lambda *args:e.ReferenceSet(['Ребёнок А'],np.array([[1.,0.]],dtype=np.float32),np.array([0]),1)
    monkeypatch.setattr(e,'iter_candidate_files',lambda *args:[photo,unknown])
    monkeypatch.setattr(e,'cleanup_stale_temp_dirs',lambda:([],[]))
    r._pipeline=lambda *args,**kw:aa
    result=r.run(ref,shoot,tmp_path/'out.csv')
    assert result.matched_pairs==result.identified_faces==1 and result.found_people==1
    assert values(photo.with_suffix('.xmp'),IPTC_NS,'PersonInImage')==['Ребёнок А']
    assert not values(unknown.with_suffix('.xmp'),IPTC_NS,'PersonInImage')
    assert REVIEW_KEYWORD not in values(unknown.with_suffix('.xmp'),DC_NS,'subject')


def test_final_pass_suggests_fragment_without_changing_identity(tmp_path):
    # A two-frame fragment outside the strict grouping radius still has
    # several independent matches within the ordinary recognition radius.
    aa = analyse(tmp_path, [-12, 0, 12, 54, 55])
    logs = []
    _, _, ids = assign_identities(aa, tmp_path, .45, .04, lambda: None,
                                 production_average=True, status_out={},
                                 refine_series=False, log=logs.append)
    assert ids[id(aa[0].faces[0])] != ids[id(aa[3].faces[0])]
    assert ids[id(aa[3].faces[0])] == ids[id(aa[4].faces[0])]
    assert len(ids) == 5
    assert any('предложено для проверки=2' in line for line in logs)


def test_clipped_provisional_face_does_not_block_its_neighbour(tmp_path):
    aa = analyse(tmp_path, [-12, 0, 12, 54, 55])
    clipped = aa[-1].faces[0]
    clipped.quality_reasons = ['лицо/голова фактически обрезаны боковым краем кадра']
    ignored = set()
    _, _, ids = assign_identities(aa, tmp_path, .45, .04, lambda: None,
                                  production_average=True, status_out={}, ignored_out=ignored,
                                  refine_series=False)
    assert ignored == {id(clipped)}
    assert len(set(ids.values())) == 2 and len(ids) == 4


def test_severe_blur_ignored_only_when_enabled(tmp_path):
    aa = analyse(tmp_path, [0], [.4])
    aa[0].faces[0].blur_score = 18
    for enabled in (False, True):
        ignored = set()
        assign_identities(aa, tmp_path, .45, .04, lambda: None, dry_run=True,
                          production_average=True, status_out={}, ignored_out=ignored,
                          reject_blur=enabled)
        assert bool(ignored) == enabled


def test_mixed_group_skips_provisional_but_solo_keeps_it(engine_module, monkeypatch, tmp_path):
    e = engine_module
    shoot = tmp_path / 'shoot'
    shoot.mkdir()
    def face(vector, x):
        box = (x, 0, x + 100, 100)
        return e.FaceRecord(np.array(vector, dtype=np.float32), box, box, .95, blur_score=90.)
    aa = []
    for i in range(4):
        path = shoot / f'IMG_{i}.CR2'
        path.write_bytes(b'photo')
        faces = [face([1, 0], 200)] if i < 3 else []
        if i in (0, 3):
            faces.insert(0, face([0, 1], 0))
        aa.append(e.ImageAnalysis(path, faces))
    wf = WorkflowOptions(scenario='discover', output='csv', xmp_enabled=True, write_people=True)
    runner = e.ChildFaceFinder(e.Settings(workflow=wf, search_depth='fast', preference_mode='off'))
    runner.engine.initialize = lambda: None
    monkeypatch.setattr(e, 'iter_candidate_files', lambda *args: [a.path for a in aa])
    monkeypatch.setattr(e, 'cleanup_stale_temp_dirs', lambda: ([], []))
    runner._pipeline = lambda *args, **kw: aa
    result = runner.run(None, shoot, tmp_path/'result.csv')
    assert result.ignored_group_faces == result.provisional_faces == result.review_photos == 1
    assert result.identity_review_photos == 1
    assert result.matched_pairs == 3
    with result.provisional_csv.open(encoding='utf-8-sig') as f:
        rows = list(csv.reader(f, delimiter=';'))
    assert len(rows) == 2 and rows[1][3] == aa[3].path.name
    mixed = aa[0].path.with_suffix('.xmp')
    solo = aa[3].path.with_suffix('.xmp')
    assert len(values(mixed, IPTC_NS, 'PersonInImage')) == 1
    assert REVIEW_KEYWORD not in values(mixed, DC_NS, 'subject')
    assert REVIEW_KEYWORD in values(solo, DC_NS, 'subject')


def test_output_numbers_follow_photo_count_not_catalog_order(engine_module, monkeypatch, tmp_path):
    e = engine_module
    shoot = tmp_path / 'shoot'
    shoot.mkdir()
    aa = []
    for i, vector in enumerate([[1, 0]] * 3 + [[0, 1]] * 5):
        path = shoot / f'IMG_{i}.CR2'
        path.write_bytes(b'photo')
        box = (0, 0, 100, 100)
        face = e.FaceRecord(np.array(vector, dtype=np.float32), box, box, .95, blur_score=90.)
        aa.append(e.ImageAnalysis(path, [face]))
    wf = WorkflowOptions(scenario='discover', output='csv', xmp_enabled=True)
    runner = e.ChildFaceFinder(e.Settings(workflow=wf, search_depth='fast', preference_mode='off'))
    runner.engine.initialize = lambda: None
    monkeypatch.setattr(e, 'iter_candidate_files', lambda *args: [a.path for a in aa])
    runner._pipeline = lambda *args, **kw: aa
    for _ in range(2):
        result = runner.run(None, shoot, tmp_path/'result.csv')
        with result.output_csv.open(encoding='utf-8-sig') as file:
            names = {row[2]: row[0] for row in list(csv.reader(file, delimiter=';'))[1:]}
        for i, analysis in enumerate(aa):
            expected = 'Лицо_002' if i < 3 else 'Лицо_001'
            assert names[analysis.path.name] == expected
            assert values(analysis.path.with_suffix('.xmp'), IPTC_NS, 'PersonInImage') == [expected]
