import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from identity_catalog import assign_identities, recognition_issues
from identity_refinement import resolve_photo, refine_neighbours
from test_identity_catalog import angled


def test_merge_fragmented_views_and_export_full_gallery(tmp_path):
    faces = [angled(i) for i in (0, 10, 45, 55)]
    analyses = [SimpleNamespace(path=tmp_path/f'{i}.cr2', faces=[f]) for i,f in enumerate(faces)]
    galleries = {}
    names, _, ids = assign_identities(analyses, tmp_path, .45, .04, lambda: None, galleries_out=galleries)
    assert len(names) == 1 and len(ids) == 4
    assert len(galleries[names[0]]) == 4
    assert len(json.loads((tmp_path/'ChildFaceFinder_people.json').read_text())['people']) == 1


def test_merge_does_not_remove_existing_ids(tmp_path):
    p = tmp_path/'ChildFaceFinder_people.json'
    p.write_text(json.dumps({'version':2, 'people':[
        {'id':'Лицо_0001','embeddings':[angled(0).embedding.tolist(),angled(10).embedding.tolist()]},
        {'id':'Лицо_0002','embeddings':[angled(45).embedding.tolist(),angled(55).embedding.tolist()]},
    ]}), encoding='utf-8')
    faces = [angled(i) for i in (0, 10, 45, 55)]
    analyses = [SimpleNamespace(path=tmp_path/f'{i}.cr2', faces=[f]) for i,f in enumerate(faces)]
    names, _, ids = assign_identities(analyses, tmp_path, .45, .04, lambda: None)
    assert set(names) == {'Лицо_0001','Лицо_0002'}
    assert ids[id(faces[0])] != ids[id(faces[-1])]


def test_global_assignment_can_resolve_competing_faces():
    a,b = object(),object()
    rows = [(a,[np.array([.20]),np.array([.24])],(None,'A',.20,'B',.24,None)),
            (b,[np.array([.21]),np.array([.58])],(None,'A',.21,'B',.58,None))]
    result = dict(resolve_photo(rows,['A','B'],.45,.04,set(),lambda:None))
    assert result[a][0] == 'B' and result[b][0] == 'A'


def test_support_multiple_samples_breaks_near_tie():
    a = object()
    rows = [(a,[np.array([.20,.23,.25]),np.array([.215,.60])],(None,'A',.20,'B',.215,'ambiguous'))]
    result = dict(resolve_photo(rows,['A','B'],.45,.04,set(),lambda:None))
    assert result[a][0] == 'A'


def test_occupied_id_cannot_be_reassigned_to_weak_face():
    a = object()
    rows = [(a,[np.array([.10]),np.array([.40])],(None,'A',.10,'B',.40,None))]
    result = dict(resolve_photo(rows,['A','B'],.45,.04,{'A'},lambda:None))
    assert result[a][0] is None


@pytest.mark.parametrize('change,accepted', [('none',True),('position',False),('sequence',False),('anchor',False),('time',False),('identity',False)])
def test_context_requires_both_neighbours_and_biometric_match(tmp_path, change, accepted):
    names = ['A','B','C']
    galleries = [np.stack([angled(x).embedding]) for x in (-40, 140,40)]
    analyses, details, anchors = [], {}, set()
    for i in range(3):
        p = tmp_path/f'IMG_{i+(2 if change=="sequence" and i==2 else 1):04}.jpg'
        exif = Image.Exif(); exif[36867] = '2026:12:04 12:00:00' if change!='time' or i!=2 else '2026:12:04 12:05:00'
        Image.new('RGB',(16,16)).save(p,exif=exif)
        a,b = angled(-40 if i!=1 else (90 if change=='identity' else 0),detector=.5 if i==1 else .9),angled(140)
        a.bbox=(40,40,140,140) if not (change=='position' and i==1) else (200,40,300,140)
        b.bbox=(350,40,450,140)
        analyses.append(SimpleNamespace(path=p,faces=[a,b],image_size=(600,400)))
        for f,name in [(a,'A'),(b,'B')]:
            if f is a and i==1:
                unknown = f
                details[id(f)]=(None,'A',.234,'C',.234,'ambiguous')
            else:
                details[id(f)]=(name,name,0.,None,None,None)
                if not (change=='anchor' and f is a and i==2): anchors.add(id(f))
    refine_neighbours(analyses,details,names,galleries,.45,.04,
                      lambda f,**kw:not recognition_issues(f,**kw),lambda:None,lambda _:None,anchor_ids=anchors)
    assert (details[id(unknown)][0]=='A') == accepted
