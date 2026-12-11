import numpy as np
import pytest
from PIL import Image
from identity_refinement import missing_face_candidates
from identity_catalog import recognition_issues


def fixture(e,tmp_path,case='normal'):
    names=['A','B','C'];vectors=np.eye(3,dtype=np.float32)
    refs=e.ReferenceSet(names,vectors,np.arange(3),3)
    details={};anchors=set();analyses=[]
    for i in range(3):
        p=tmp_path/f'IMG_{i+1:04}.jpg'
        exif=Image.Exif()
        if case!='no-time':exif[36867]='2026:12:04 12:00:00'
        Image.new('RGB',(16,16)).save(p,exif=exif)
        faces=[]
        for j,name in enumerate(names):
            if i==1 and j==0:continue
            x=30+j*120+(60 if i==1 and j==1 and case=='moved' else 0)
            b=(x,30,x+80,110)
            f=e.FaceRecord(vectors[j].copy(),b,tuple(map(float,b)),.9,blur_score=100.,pose=(0.,0.,0.))
            faces.append(f);details[id(f)]=(name,name,0.,None,None,None);anchors.add(id(f))
        if i==1 and case=='occupied':
            f=e.FaceRecord(vectors[0].copy(),(30,30,110,110),(30.,30.,110.,110.),.15)
            faces.append(f);details[id(f)]=(None,'',float('inf'),None,None,'weak')
        analyses.append(e.ImageAnalysis(p,faces,image_size=(500,200),source_stamp=e.file_stamp(p)))
    return refs,analyses,details,anchors


@pytest.mark.parametrize('case,expected',[('normal',1),('occupied',0),('moved',0),('no-time',0)])
def test_missing_region_only_with_stable_anchors_and_empty_slot(engine_module,tmp_path,case,expected):
    refs,analyses,details,anchors=fixture(engine_module,tmp_path,case)
    rows=missing_face_candidates(analyses,details,anchors,lambda f,**kw:not recognition_issues(f,**kw),lambda:None)
    assert len(rows)==expected
    if expected:assert rows[0][0] is analyses[1] and rows[0][1:3]==((30,30,110,110),'A')


@pytest.mark.parametrize('correct',[True,False])
def test_missing_face_requires_independent_biometric_confirmation(engine_module,monkeypatch,tmp_path,correct):
    e=engine_module;refs,analyses,details,anchors=fixture(e,tmp_path)
    r=e.ChildFaceFinder(e.Settings());r.engine.detector=object()
    monkeypatch.setattr(e,'decode_image',lambda *args:np.zeros((200,500,3),np.uint8))
    def redetect(image,b):
        return e.FaceRecord(refs.matrix[0 if correct else 1].copy(),b,tuple(map(float,b)),.9,blur_score=100.,pose=(0.,0.,0.))
    r.engine.redetect_face=redetect
    result=r._retry_missing_faces(analyses,details,refs,refs,anchors,tmp_path)
    assert len(result)==int(correct) and len(analyses[1].faces)==2+int(correct)
    if correct:
        face=analyses[1].faces[-1]
        assert details[id(face)][0]=='A' and face.source=='series-missing' and id(face) not in anchors


def test_missing_face_run_counts_and_csv(engine_module,monkeypatch,tmp_path):
    e=engine_module;refs,analyses,details,anchors=fixture(e,tmp_path)
    r=e.ChildFaceFinder(e.Settings());r.engine.detector=object();r.engine.initialize=lambda:None
    r._build_references=lambda *args:refs;r._pipeline=lambda *args,**kw:analyses
    monkeypatch.setattr(e,'iter_candidate_files',lambda *args:[a.path for a in analyses])
    monkeypatch.setattr(e,'cleanup_stale_temp_dirs',lambda:([],[]))
    monkeypatch.setattr(e,'decode_image',lambda *args:np.zeros((200,500,3),np.uint8))
    r.engine.redetect_face=lambda image,b:e.FaceRecord(refs.matrix[0].copy(),b,tuple(map(float,b)),.9,blur_score=100.,pose=(0.,0.,0.))
    result=r.run(tmp_path,tmp_path,tmp_path/'result.csv')
    assert result.detected_faces==result.identified_faces==9 and result.unidentified_faces==0
    assert result.matched_pairs==9


def candidate_rows(analyses, details, anchors, **kwargs):
    return missing_face_candidates(analyses, details, anchors,
        lambda f, **kw: not recognition_issues(f, **kw), lambda: None, **kwargs)


@pytest.mark.parametrize('gap,maximum,expected', [(3,5,1),(3,2,0),(6,5,0)])
def test_missing_respects_configured_filename_gap(engine_module,tmp_path,gap,maximum,expected):
    e=engine_module; _,analyses,details,anchors=fixture(e,tmp_path)
    # Move the files in reverse order to avoid overwriting originals.
    for i in (2,1):
        a=analyses[i]; new=tmp_path/f'IMG_{1+i*gap:04}.jpg'
        a.path.rename(new); a.path=new
    stats={}
    rows=candidate_rows(analyses,details,anchors,max_filename_gap=maximum,diagnostics=stats)
    assert len(rows)==expected
    assert stats['троек проверено']==1
    assert stats['свободная область найдена' if expected else 'разрыв номеров']==1


def add_extra(e, a, details, anchors, name='D'):
    b=(410,30,490,110)
    f=e.FaceRecord(np.array([1.,0.,0.],dtype=np.float32),b,tuple(map(float,b)),.9,blur_score=100.,pose=(0.,0.,0.))
    a.faces.append(f);details[id(f)]=(name,name,0.,None,None,None);anchors.add(id(f))


def test_extra_person_on_one_neighbour_does_not_break_stable_core(engine_module,tmp_path):
    e=engine_module; _,analyses,details,anchors=fixture(e,tmp_path)
    add_extra(e, analyses[0], details, anchors)
    rows=candidate_rows(analyses,details,anchors)
    assert len(rows)==1 and rows[0][2]=='A'


def test_middle_frame_foreign_identity_blocks_prediction(engine_module,tmp_path):
    e=engine_module; _,analyses,details,anchors=fixture(e,tmp_path)
    add_extra(e, analyses[1], details, anchors)
    stats={}
    assert not candidate_rows(analyses,details,anchors,diagnostics=stats)
    assert stats['изменился состав среднего кадра']==1


@pytest.mark.parametrize('case,reason',[('occupied','область уже занята'),('moved','нестабильная геометрия среднего кадра'),('no-time','нет времени съёмки')])
def test_missing_diagnostic_explains_rejection(engine_module,tmp_path,case,reason):
    _,analyses,details,anchors=fixture(engine_module,tmp_path,case)
    stats={}
    assert not candidate_rows(analyses,details,anchors,diagnostics=stats)
    assert stats[reason]==1 and stats['троек проверено']==1


@pytest.mark.parametrize('date',['2026:12:04 12:01:00','2026:12:04 11:59:59'])
def test_metadata_time_gap_or_reverse_order_blocks_prediction(engine_module,tmp_path,date):
    _,analyses,details,anchors=fixture(engine_module,tmp_path)
    exif=Image.Exif();exif[36867]=date
    Image.new('RGB',(16,16)).save(analyses[1].path,exif=exif)
    stats={}
    assert not candidate_rows(analyses,details,anchors,diagnostics=stats)
    assert stats['разрыв времени или обратный порядок']==1


def test_flexible_context_with_one_anchor_and_two_missing(engine_module,tmp_path):
    _,analyses,details,anchors=fixture(engine_module,tmp_path)
    middle=analyses[1]
    middle.faces.pop(0)
    rows=candidate_rows(analyses,details,anchors,flexible=True)
    assert [r[2] for r in rows]==['A','B']
    assert not candidate_rows(analyses,details,anchors)


def test_flexible_context_allows_new_person_and_uses_primary_support(engine_module,tmp_path):
    e=engine_module;_,analyses,details,anchors=fixture(e,tmp_path)
    add_extra(e,analyses[1],details,anchors)
    support=set(anchors)
    # All observations passed the initial match, but none is a strict anchor.
    for a in analyses:
        for f in a.faces: f.det_score=.5
    rows=candidate_rows(analyses,details,set(),flexible=True,support_ids=support)
    assert [r[2] for r in rows]==['A']
    assert not candidate_rows(analyses,details,set(),flexible=True)


def test_flexible_context_corrects_small_common_shift(engine_module,tmp_path):
    _,analyses,details,anchors=fixture(engine_module,tmp_path)
    for f in analyses[1].faces:
        f.bbox=tuple(v+10 if i%2==0 else v for i,v in enumerate(f.bbox))
    rows=candidate_rows(analyses,details,anchors,flexible=True)
    assert len(rows)==1 and rows[0][1]==(40,30,120,110)


@pytest.mark.parametrize('case',['occupied','moved','no-time'])
def test_flexible_context_retains_safety_checks(engine_module,tmp_path,case):
    _,analyses,details,anchors=fixture(engine_module,tmp_path,case)
    assert not candidate_rows(analyses,details,anchors,flexible=True)


def test_multiple_missing_faces_processed_in_same_frame(engine_module,monkeypatch,tmp_path):
    e=engine_module;refs,analyses,details,anchors=fixture(e,tmp_path)
    analyses[1].faces.pop(0)
    r=e.ChildFaceFinder(e.Settings());r.engine.detector=object()
    monkeypatch.setattr(e,'decode_image',lambda *args:np.zeros((200,500,3),np.uint8))
    r.engine.redetect_face=lambda image,b:e.FaceRecord(refs.matrix[0 if b[0]<100 else 1].copy(),b,tuple(map(float,b)),.9,blur_score=100.,pose=(0.,0.,0.))
    result=r._retry_missing_faces(analyses,details,refs,refs,anchors,tmp_path)
    assert len(result)==2 and len(analyses[1].faces)==3
    assert {details[id(f)][0] for f in analyses[1].faces}=={'A','B','C'}
