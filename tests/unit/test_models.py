import pytest

torch = pytest.importorskip("torch")

from src.models.architectures import build_model, count_parameters  # noqa: E402
from src.utils.config import load_config  # noqa: E402

PRESETS = list(load_config()["models"]["presets"])


@pytest.mark.parametrize("preset", PRESETS)
def test_every_preset_forward_shape_and_grad(preset):
    cfg = load_config()["models"]
    m = build_model(cfg, preset, input_size=20, num_classes=6)
    x = torch.randn(4, 50, 20)
    out = m(x)
    assert out.shape == (4, 6)
    out.sum().backward()
    assert count_parameters(m) > 0


def test_bilstm_has_more_params_than_simple_rnn():
    cfg = load_config()["models"]
    assert count_parameters(build_model(cfg, "bilstm", 20, 6)) > count_parameters(build_model(cfg, "rnn", 20, 6))


def test_deep_has_more_params_than_shallow():
    cfg = load_config()["models"]
    assert count_parameters(build_model(cfg, "deep_rnn", 20, 6)) > count_parameters(build_model(cfg, "rnn", 20, 6))


def test_eval_mode_is_deterministic():
    cfg = load_config()["models"]
    m = build_model(cfg, "cnn_bilstm", 20, 6).eval()
    x = torch.randn(2, 40, 20)
    assert torch.allclose(m(x), m(x))
