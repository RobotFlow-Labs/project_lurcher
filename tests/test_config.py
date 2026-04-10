from anima_lurcher.config import load_config


def test_load_config_defaults():
    cfg = load_config("configs/default.toml")
    assert cfg.codename == "LURCHER"
    assert cfg.sgla.start_layer == 8
    assert cfg.yolo26.base_model.startswith("yolo26")
