from anima_lurcher.yolo26 import load_yolo26


def test_yolo26_runtime_object_shape():
    runtime, model = load_yolo26("yolo26m.pt", backend="cpu")
    assert runtime.model_name == "yolo26m.pt"
    assert runtime.backend == "cpu"
    assert isinstance(runtime.loaded, bool)
    if runtime.loaded:
        assert model is not None
