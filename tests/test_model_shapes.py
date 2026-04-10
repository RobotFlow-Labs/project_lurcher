import torch

from anima_lurcher.model import LGTrackLite


def test_lgtrack_lite_forward_shapes():
    model = LGTrackLite()
    model.eval()

    template = torch.randn(2, 3, 128, 128)
    search = torch.randn(2, 3, 256, 256)

    with torch.no_grad():
        out = model(template, search)

    assert out.pred_boxes.shape == (2, 4)
    assert out.score_map.shape[0] == 2
    assert out.selector_probs.shape[0] == 2
