"""Reference mode must improve only undecided identities, not quality rules."""
import csv
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from identity_catalog import recognition_issues
from identity_refinement import refine_reference_matches
from test_identity_catalog import angled


def reference_set(groups):
    return NS(person_ids=list(groups),
              matrix=np.stack([angled(x).embedding for xs in groups.values() for x in xs]),
              ref_person_indices=np.repeat(np.arange(len(groups)), [len(xs) for xs in groups.values()]),
              file_count=sum(map(len, groups.values())))


def refine(analyses, details, refs, anchors=()):
    return refine_reference_matches(analyses, details, refs, .45, .04,
                                    lambda f, **kw: not recognition_issues(f, **kw),
                                    lambda: None, lambda _: None, anchor_ids=set(anchors))


@pytest.mark.parametrize('duplicate,expected', [(False, 'A'), (True, None)])
def test_original_reference_support_requires_distinct_samples(tmp_path, duplicate, expected):
    f = angled(0, detector=.5)
    rows = {id(f): (None, 'A', .20, 'B', .212, 'слишком близкая вторая цель')}
    a = NS(path=tmp_path/'IMG_0001.jpg', faces=[f])
    refs = reference_set({'A': [-36.87, -36.87 if duplicate else 39], 'B': [38]})
    refine([a], rows, refs)
    assert rows[id(f)][0] == expected


def test_new_gallery_cannot_replace_existing_assignment(tmp_path):
    a, b = angled(0), angled(0, detector=.5)
    known = ('A', 'A', .15, 'B', .6, None)
    details = {id(a): known, id(b): (None, 'A', .2, 'B', .212, 'conflict')}
    analysis = NS(path=tmp_path/'IMG_0001.jpg', faces=[a,b])
    refine([analysis], details, reference_set({'A': [-36.87, 39], 'B': [38]}))
    assert details[id(a)] == known
    assert details[id(b)][0] is None


@pytest.mark.parametrize('same_photo,expected', [(False, 'A'), (True, None)])
def test_session_support_must_come_from_another_photo(tmp_path, same_photo, expected):
    f, anchor = angled(0, detector=.5), angled(-20)
    known = ('A', 'A', .045, 'B', .47, None)
    details = {id(f): (None,'A',.20,'B',.212,'ambiguous'), id(anchor): known}
    a = NS(path=tmp_path/'IMG_0001.jpg', faces=[f, anchor] if same_photo else [f])
    analyses = [a] if same_photo else [a, NS(path=tmp_path/'IMG_0002.jpg', faces=[anchor])]
    refine(analyses, details, reference_set({'A': [-36.87], 'B': [38]}), [id(anchor)])
    assert details[id(f)][0] == expected
    assert details[id(anchor)] == known


@pytest.mark.parametrize('change,accepted', [('none',True), ('extra-near',False), ('moved',False),
                                             ('weak-detector',False), ('extra-known',False)])
def test_context_reference_mode_with_unrelated_detections(tmp_path, change, accepted):
    refs = reference_set({'A': [-40], 'B': [140], 'C': [40], 'D': [-140]})
    analyses, details, anchors = [], {}, set()
    for i in range(3):
        path = tmp_path/f'IMG_{i+1:04}.jpg'
        exif = Image.Exif(); exif[36867] = '2026:12:04 12:00:00'
        Image.new('RGB',(16,16)).save(path,exif=exif)
        a = angled(-40 if i!=1 else 0, detector=.2 if i==1 and change=='weak-detector' else .9)
        b, d = angled(140), angled(-140)
        a.bbox=(40,40,140,140)
        b.bbox=(200,40,300,140) if not (i==1 and change=='moved') else (250,40,350,140)
        d.bbox=(400,40,500,140)
        stray=angled(90, detector=.1)
        stray.bbox=(40,40,140,140) if i==1 and change=='extra-near' else (40,250,140,350)
        details[id(stray)] = (None,'',float('inf'),None,None,'низкая уверенность детектора')
        if i==1 and change=='extra-known':
            details[id(stray)] = ('C','C',.1,None,None,None)
        for f,name in [(a,'A'),(b,'B'),(d,'D')]:
            if f is a and i==1:
                unknown = f
                details[id(f)]=(None,'A',.234,'C',.234,'ambiguous')
            else:
                details[id(f)]=(name,name,0.,None,None,None)
                anchors.add(id(f))
        analyses.append(NS(path=path,faces=[a,b,d,stray],image_size=(600,400)))
    _, contextual = refine(analyses, details, refs, anchors)
    assert (details[id(unknown)][0]=='A') == accepted
    assert (id(unknown) in contextual) == accepted


def test_reference_run_ambiguous_refinement_is_not_selected(engine_module, monkeypatch, tmp_path):
    e = engine_module
    photo = tmp_path/'IMG_0001.CR2'; photo.write_bytes(b'original')
    refs = reference_set({'A': [-36.87, 39], 'B': [38]})
    f = e.FaceRecord(angled(0).embedding, (0,0,100,100),(0,0,100,100),.5,
                     quality_reasons=['закрытые глаза'], blur_score=100.)
    logs = []
    runner = e.ChildFaceFinder(e.Settings(write_xmp_tags=True), log=logs.append)
    runner.engine.initialize = lambda: None
    runner._build_references = lambda *args: refs
    runner._pipeline = lambda *args, **kw: [e.ImageAnalysis(photo,[f],image_size=(600,400))]
    monkeypatch.setattr(e,'iter_candidate_files',lambda *args:[photo])
    monkeypatch.setattr(e,'cleanup_stale_temp_dirs',lambda:([],[]))
    out = tmp_path/'result.csv'
    result=runner.run(tmp_path,tmp_path,out)
    assert result.identified_faces == 0 and result.matched_pairs == 0 and result.rejected_pairs == 0
    assert result.review_rows == 1
    assert not photo.with_suffix('.xmp').exists()
    with result.review_csv.open(encoding='utf-8-sig') as file:
        row=list(csv.reader(file,delimiter=';'))[1]
        assert 'нет однозначного подтверждения исходным эталоном' in row[6]
    assert any('Финальная проверка исходных эталонов: исключено=1' in x for x in logs)
    assert any('галереи=+1' in x for x in logs)
    assert any('Время этапа — Декодирование и нейросетевой анализ' in x for x in logs)
    assert any('Время обработки:' in x for x in logs)
