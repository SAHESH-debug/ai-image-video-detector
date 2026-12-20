"""Source routing, split integrity and decision checks for the two upload sections."""
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from scripts.tune_sources import calibrate, check_disjoint, CONFIG, load_matched
from spai_mini.media_review import Frame, load_rule, decision_values, video_adapter
from spai_mini.media_ui import photo_result
from spai_mini.source_heads import predict


def test_mode_and_verdict_follow_the_chosen_source(monkeypatch):
    monkeypatch.setattr("spai_mini.media_review.load_rule", lambda _: (dict(weak=.1, strong=.5), {}))
    monkeypatch.setattr("spai_mini.media_review.video_adapter", lambda: (dict(weak=.1, strong=.5), {}))
    def score(_, image, mode):
        return Frame(0.,{"photo":10., "video":-10.}[mode],False)
    monkeypatch.setattr("spai_mini.media_ui.score_frame",score)
    image = Image.new("RGB",(128,128))
    for screenshot, expected, title in ((True,"Video frame","Likely real"),
                                        (False,"Regular image","Likely AI-generated")):
        html = photo_result(None,image,screenshot)
        assert expected in html and title in html


def test_separate_uploads_and_outputs():
    import app
    config = app.create_demo().get_config_file()
    tabs = [c["props"]["label"] for c in config["components"] if c["type"]=="tabitem"]
    assert tabs == ["YouTube frames","Regular images"]
    events = {c["api_name"]:c for c in config["dependencies"]}
    for field in ["inputs","outputs"]:
        ids = [events[k][field][0] for k in ("check_image","check_youtube","check_video")]
        assert len(set(ids))==3


@pytest.mark.parametrize("score, label", [(8.0,"AI-generated"),(-8.0,"real")])
def test_jpeg_disagreement_reduces_confidence_only(monkeypatch,score,label):
    monkeypatch.setattr("spai_mini.media_review.load_rule", lambda _: (dict(weak=.1, strong=.5), {}))
    monkeypatch.setattr("spai_mini.media_review.video_adapter", lambda: (dict(weak=.1, strong=.5), {}))
    scores = iter([score, -score])
    monkeypatch.setattr("spai_mini.media_ui.score_frame",
                        lambda *args: Frame(0.,next(scores),False))
    result = photo_result(None, Image.new("RGB",(128,128)), True)
    assert "Leans "+label in result
    assert "Low confidence" in result and "JPEG copy" in result


@pytest.mark.skipif(not Path("verified/sources/settings.json").is_file(), reason="Requires local verified/sources/settings.json")
def test_source_models_and_batch_predictions():
    x = np.random.default_rng(901).normal(size=(4,1028)).astype("float32")
    assert load_rule("video")[0]["sha256"] != load_rule("photo")[0]["sha256"]
    for mode in CONFIG:
        spec, params = load_rule(mode)
        result = decision_values(x,mode)
        assert result.shape == (4,)
        for i in range(len(x)):
            expected=predict(x[i],params)-spec["threshold"]
            if mode=="video":
                policy,adapter=video_adapter()
                z=np.clip((x[i]-adapter["center"])/adapter["scale"],-5,5)
                current=np.clip(z@adapter["beta"],-1.5,1.5)
                old=np.tanh(expected/policy["old_scale"])
                expected=old*(1-policy["mix"])+current*policy["mix"]-policy["threshold"]
            assert result[i] == pytest.approx(expected, abs=1e-4)
        assert all(fp<=limit for fp,limit in zip(spec["calibration_fpr"],spec["limits"]))
        assert np.mean(spec["calibration_fpr"])<=.10
    with pytest.raises(ValueError):
        decision_values(x,"unknown")


def test_calibration_checks_each_view_and_orientation():
    y = np.arange(400)%2
    x = np.random.default_rng(222).normal(size=(400,3)) + 3*y[:,None]
    x[:,2] += .7
    for _, weights, limits in CONFIG.values():
        rule = calibrate(y,x,weights,limits)
        assert np.all(np.array(rule["calibration_fpr"])<=limits)
        assert min(rule["calibration_recall"])>.7


def test_reject_duplicates_and_out_of_order_views(tmp_path):
    p = dict(ids=np.array(["x","y"]), y=np.array([0,1]))
    with pytest.raises(ValueError,match="Duplicate"):
        check_disjoint(p,p)
    np.savez(tmp_path/"part.npz",**p,modes=["original","jpeg","resize","avc","screen"])
    np.savez(tmp_path/"part_stream.npz",ids=p["ids"][::-1],y=p["y"])
    with pytest.raises(ValueError,match="mismatched"):
        load_matched(tmp_path,"part")
