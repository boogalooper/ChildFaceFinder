from preference_path import resolve_personal_path
import pytest


@pytest.mark.parametrize('mode', ['personal', 'combined'])
def test_autofill_personal_model(tmp_path, mode):
    default = tmp_path / 'models' / 'personal_model' / 'personal_preference.onnx'
    default.parent.mkdir(parents=True)
    default.touch()
    assert resolve_personal_path(mode, '', default) == str(default)
    assert resolve_personal_path(mode, str(tmp_path / 'gone.onnx'), default) == str(default)
    custom = tmp_path / 'custom.onnx'
    custom.touch()
    assert resolve_personal_path(mode, str(custom), default) == str(custom)


def test_no_model_or_public_mode(tmp_path):
    default = tmp_path / 'personal_preference.onnx'
    assert resolve_personal_path('personal', '', default) == ''
    default.touch()
    for mode in ('public', 'off'):
        assert resolve_personal_path(mode, '', default) == ''
        assert resolve_personal_path(mode, 'custom.onnx', default) == 'custom.onnx'
