import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from time import sleep
import pytest
import numpy as np
from gpu_memory import GpuBudget, GpuExecutionError, is_memory_error, is_cuda_error


def budget(workers=8, gib=8, enabled=True, probe=lambda: (32768, 25000)):
    return GpuBudget(workers, gib, enabled, lambda _: None, lambda: None, probe=probe)


def test_shared_budget_is_divided_between_four_models():
    g = budget()
    name, options = g.providers()[0]
    assert name == 'CUDAExecutionProvider'
    assert int(options['gpu_mem_limit']) == (8192*60//100)*1024**2
    from gpu_memory import MODEL_WEIGHTS
    allocations = {role: int(g.providers(role)[0][1]['gpu_mem_limit']) for role in MODEL_WEIGHTS}
    assert sum(allocations.values()) <= 8*1024**3
    assert allocations['recognition'] > allocations['detection'] > allocations['landmark_2d_106']
    assert options['arena_extend_strategy'] == 'kSameAsRequested'
    assert options['cudnn_conv_algo_search'] == 'HEURISTIC'
    assert options['cudnn_conv_use_max_workspace'] == '0'
    assert g.limit == 4


def test_free_memory_reduces_budget_and_concurrency():
    g = budget(probe=lambda: (8192, 5120))
    assert g.budget_mib == 4096 and g.limit == 2
    with pytest.raises(GpuExecutionError, match='Недостаточно'):
        budget(probe=lambda: (8192, 2048))
    assert budget(probe=lambda: None).limit == 4
    assert budget(workers=1).limit == 1
    assert budget(enabled=False).providers() == ['CUDAExecutionProvider']
    assert budget(enabled=False).limit == 8


def test_live_pressure_reduces_concurrency():
    values = iter([(32768, 25000), (32768, 512)])
    g = budget(probe=lambda: next(values))
    g.last_probe -= 10
    assert g.run(lambda: 'ok') == 'ok'
    assert g.limit == 2


def test_concurrent_jobs_respect_budget():
    g = budget()
    active = peak = 0
    lock = threading.Lock()
    def work():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        sleep(.015)
        with lock:
            active -= 1
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: g.run(work), range(24)))
    assert 1 <= peak <= 4 and g.active == 0


def test_oom_retries_then_reduces_batch_and_parallelism():
    g = budget(); calls = []
    def work():
        calls.append(g.limit)
        if len(calls) == 1:
            raise RuntimeError('CUDA failure 2: out of memory')
        return 42
    assert g.run(work) == 42 and calls == [4, 2]
    g.reduce_batch(32); g.reduce_batch(16); g.reduce_batch(32)
    assert g.batch_limit == 16 and g.limit == 1 and g.active == 0


def test_fatal_gpu_failure_stops_subsequent_work():
    g = budget(); calls = []
    def fail():
        calls.append(1)
        raise RuntimeError('Failed to allocate memory for requested buffer')
    with pytest.raises(GpuExecutionError): g.run(fail)
    assert len(calls) == 4 and g.limit == 1 and g.active == 0
    with pytest.raises(GpuExecutionError): g.run(lambda: pytest.fail('must not launch more GPU work'))
    g = budget()
    with pytest.raises(GpuExecutionError): g.run(lambda: (_ for _ in ()).throw(RuntimeError('CUDA error: illegal memory access')))
    assert g.active == 0 and g.limit == 4
    assert not is_cuda_error(ValueError('bad image'))
    assert is_memory_error(RuntimeError('CUDNN_STATUS_ALLOC_FAILED'))


def test_memory_settings_do_not_invalidate_cache(engine_module,tmp_path):
    from analysis_cache import signature
    e = engine_module
    (tmp_path/'det.onnx').write_bytes(b'model')
    cfg = e.Settings()
    engine = SimpleNamespace(provider='CUDAExecutionProvider',preference_model=None)
    key = signature(cfg,engine,False,tmp_path)
    cfg.gpu_memory_budget_gib = 12; cfg.gpu_memory_safe_mode = False
    assert key == signature(cfg,engine,False,tmp_path)


def test_engine_releases_all_cuda_references(engine_module):
    e = engine_module; eng = e.FaceEngine(e.Settings())
    model = object(); eng.detector = model; eng.recognition_model = model
    eng.landmark_models = [model]; eng._thread_state.detector = model
    analyzer = SimpleNamespace(det_model=model,models={'detection':model})
    eng.analyzer = analyzer; eng.preference_model = object()
    eng.release_models()
    assert eng.analyzer is eng.detector is eng.recognition_model is None
    assert not eng.landmark_models and not hasattr(eng._thread_state,'detector')
    assert analyzer.det_model is None and not analyzer.models
    assert eng.preference_model is not None  # needed until cache refresh finishes
    eng.close(); assert eng.preference_model is None


def test_pipeline_propagates_gpu_error_not_unreadable_photo(engine_module,monkeypatch,tmp_path):
    e = engine_module; r = e.ChildFaceFinder(e.Settings())
    r.engine.gpu_budget = budget(workers=1)
    monkeypatch.setattr(e,'decode_image',lambda *args:np.zeros((2,2,3),dtype=np.uint8))
    monkeypatch.setattr(e,'signature',lambda *args:None)
    def fail(*args): raise RuntimeError('CUDA error: illegal memory access')
    r.engine.analyze = fail
    with pytest.raises(GpuExecutionError): list(r._pipeline([tmp_path/'a.jpg'],tmp_path))
    assert not any(t.name.startswith(('cff-infer','cff-decode')) for t in threading.enumerate())


def test_run_always_closes_engine_on_failure(engine_module,monkeypatch,tmp_path):
    e = engine_module; r = e.ChildFaceFinder(e.Settings()); out=tmp_path/'result.csv'
    out.write_bytes(b'old')
    calls=[]
    def fail(*args): raise GpuExecutionError('simulated fatal failure')
    r._run = fail; r.engine.close = lambda: calls.append('closed')
    with pytest.raises(GpuExecutionError): r.run(tmp_path,tmp_path,out)
    assert calls == ['closed'] and out.read_bytes() == b'old'


def test_arcface_batch_reduces_on_oom_without_losing_observations(engine_module,monkeypatch):
    import sys
    import types
    e = engine_module
    eng=e.FaceEngine(e.Settings(recognition_batch_size=4))
    eng.gpu_budget=budget()
    common=types.ModuleType('insightface.app.common'); common.Face=SimpleNamespace
    utils=types.ModuleType('insightface.utils')
    utils.face_align=SimpleNamespace(norm_crop=lambda image,landmark,image_size: landmark[0,0])
    monkeypatch.setitem(sys.modules,'insightface.app.common',common)
    monkeypatch.setitem(sys.modules,'insightface.utils',utils)
    calls=[]
    def get_feat(chunk):
        calls.append(len(chunk))
        if len(chunk)>2:
            raise RuntimeError('CUDA failure 2: out of memory')
        return np.array([[x,1] for x in chunk],dtype=np.float32)
    eng.recognition_model=SimpleNamespace(get_feat=get_feat,input_size=(112,112))
    monkeypatch.setattr(eng,'_record_from_face',lambda image,face,candidate,**kw: face.embedding)
    box=(0,0,100,100)
    candidates=[e.FaceCandidate(box,box,np.full((5,2),i,dtype=np.float32),.9) for i in range(5)]
    output=eng.run_inference(lambda: eng._analyze_candidates(np.zeros((100,100,3),np.uint8),candidates))
    assert calls==[4,2,2,1]
    np.testing.assert_array_equal(output,[[i,1] for i in range(5)])
    assert eng.gpu_budget.batch_limit==2 and eng.gpu_budget.limit==4


def test_first_batch_oom_does_not_reduce_other_gpu_work():
    g = budget()
    assert g.current_batch(64) == 64
    g.reduce_batch(32, RuntimeError('out of memory'))
    assert g.limit == 4 and g.current_batch(64) == 32
    g.reduce_batch(16)
    assert g.limit == 2 and g.current_batch(64) == 16
    assert g.oom_count == 2


def test_recovery_after_stable_observations_is_bounded(monkeypatch):
    import gpu_memory as gm
    g = budget()
    g.current_batch(64)
    g.reduce_batch(32); g.reduce_batch(16)
    assert g.limit == 2
    for expected in [(3,16),(4,16),(4,32),(4,64),(4,64)]:
        g.last_pressure -= gm.RECOVERY_SECONDS + 1
        for _ in range(gm.RECOVERY_SUCCESSES):
            g.run(lambda: True)
        assert (g.limit,g.current_batch(64)) == expected
    assert g.capacity == 4
    g.reduce_batch(32)
    assert g.recovery_delay >= gm.RECOVERY_SECONDS * 2


def test_recovery_does_not_raise_limit_under_low_vram():
    import gpu_memory as gm
    g = budget()
    g.current_batch(64); g.reduce_batch(32); g.reduce_batch(16)
    g.telemetry = (32768, 1500)
    g.last_pressure -= 100
    for _ in range(gm.RECOVERY_SUCCESSES * 2):
        g.run(lambda: True)
    assert (g.limit,g.current_batch(64)) == (2,16)


def test_report_distinguishes_device_sample_from_process_usage():
    logs=[]
    readings=iter([(32768,30000),(32768,23000),(32768,29500)])
    g=GpuBudget(8,8,True,logs.append,lambda:None,probe=lambda:next(readings))
    g.report('перед'); g.report('после')
    assert g.peak_used_mib==9768
    assert 'макс. занято на GPU (по выборкам)=9768 МиБ' in logs[-1]
    assert 'свободно=29500 МиБ' in logs[-1]


def test_single_face_oom_is_retried_by_admission_not_infinite_batch_loop(engine_module,monkeypatch):
    import sys,types
    e=engine_module; eng=e.FaceEngine(e.Settings())
    eng.gpu_budget=budget(workers=1)
    common=types.ModuleType('insightface.app.common'); common.Face=SimpleNamespace
    utils=types.ModuleType('insightface.utils'); utils.face_align=SimpleNamespace(norm_crop=lambda *a,**kw:0)
    monkeypatch.setitem(sys.modules,'insightface.app.common',common)
    monkeypatch.setitem(sys.modules,'insightface.utils',utils)
    calls=[]
    def fail(chunk):
        calls.append(len(chunk)); raise RuntimeError('CUDA failure 2: out of memory')
    eng.recognition_model=SimpleNamespace(get_feat=fail,input_size=(112,112))
    box=(0,0,100,100)
    with pytest.raises(GpuExecutionError):
        eng.run_inference(lambda:eng._analyze_candidates(np.zeros((100,100,3),np.uint8),[e.FaceCandidate(box,box,np.zeros((5,2)),.9)]))
    assert calls==[1,1,1,1]


@pytest.mark.parametrize('safe,has_cuda',[(True,True),(False,True),(True,False)])
def test_model_sessions_get_individual_limits_before_prepare(engine_module,monkeypatch,safe,has_cuda):
    import sys,types
    import gpu_memory as gm
    e=engine_module; calls=[]
    class Session:
        def __init__(self,role,providers): self.role=role; self.providers=providers
        def set_providers(self,providers):
            self.providers=providers; calls.append((self.role,providers))
        def get_providers(self):
            return [p[0] if isinstance(p,tuple) else p for p in self.providers]
        def disable_fallback(self): self.fallback_disabled=True
    class Analysis:
        def __init__(self,*,allowed_modules,providers,**kw):
            self.models={role:SimpleNamespace(session=Session(role,providers)) for role in allowed_modules}
            self.det_model=self.models['detection']
            calls.append(('initial',providers))
        def prepare(self,**kw):
            assert kw['ctx_id']==(0 if has_cuda else -1)
            if safe and has_cuda:
                assert all(m.session.fallback_disabled for m in self.models.values())
            calls.append(('prepare',kw))
        def get(self,image): return []
    ort=types.ModuleType('onnxruntime')
    ort.get_available_providers=lambda: ['CUDAExecutionProvider','CPUExecutionProvider'] if has_cuda else ['CPUExecutionProvider']
    app=types.ModuleType('insightface.app'); app.FaceAnalysis=Analysis
    monkeypatch.setitem(sys.modules,'onnxruntime',ort)
    monkeypatch.setitem(sys.modules,'insightface.app',app)
    monkeypatch.setattr(e,'ensure_antelopev2',lambda:None)
    monkeypatch.setattr(e,'GpuBudget',lambda w,b,s,l,c:gm.GpuBudget(w,b,s,l,c,probe=lambda:(32768,25000)))
    eng=e.FaceEngine(e.Settings(gpu_memory_safe_mode=safe,require_gpu=False))
    eng.initialize()
    if safe and has_cuda:
        assert calls[0]==('initial',['CPUExecutionProvider'])
        assert dict(calls[1:-1])=={r:eng.gpu_budget.providers(r) for r in gm.MODEL_WEIGHTS}
        assert eng.gpu_budget.batch_ceiling==64
    else:
        assert len(calls)==2
        assert calls[0]==('initial',['CUDAExecutionProvider'] if has_cuda else ['CPUExecutionProvider'])
    eng.close()
