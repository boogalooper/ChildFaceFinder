from pathlib import Path


def test_service_files_are_not_photos_and_are_not_deleted(engine_module,tmp_path):
    p=tmp_path
    keep=['photo.jpg','unknown.fooraw','nested/image.NEF','sidecars/photo.CR3','cache/actual.jpg','nested/Sidecars/photo.tif']
    skip=['photo.jpg.CULL','photo.jpg.rpd','photo.lock','sidecars/cache/a.preview.jpg','nested/Sidecars/CACHE/b.preview.jpg','nested/a.cull','a.xmp']
    for name in keep+skip:
        f=p/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b'test')
    scan=engine_module.iter_candidate_files
    assert {x.relative_to(p).as_posix() for x in scan(p,True)}==set(keep)
    assert {x.name for x in scan(p,False)}=={'photo.jpg','unknown.fooraw'}
    assert all((p/x).read_bytes()==b'test' for x in keep+skip)
