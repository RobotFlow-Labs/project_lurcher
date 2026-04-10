from anima_lurcher.device import resolve_backend


def test_resolve_backend_cpu_explicit():
    runtime = resolve_backend("cpu")
    assert runtime.backend == "cpu"
    assert runtime.torch_device == "cpu"


def test_resolve_backend_auto_returns_known_backend():
    runtime = resolve_backend("auto")
    assert runtime.backend in {"mlx", "cuda", "cpu"}
