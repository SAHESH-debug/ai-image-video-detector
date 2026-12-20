"""Motion, fallback, calibration and batch parity regressions for full video uploads."""
from pathlib import Path
import numpy as np
import pytest
from spai_mini.sequence import (describe_burst, load_sequence_model,
                                pooled_features, sequence_scores, temporal_features)
from spai_mini.media_review import Frame, review_clip


def test_short_motion_measurement():
    x=np.zeros((12,3,180,320),dtype=np.float32)
    still=describe_burst(x)
    x[1::2,:,60:130,110:215]=128.
    moving=describe_burst(x)
    assert np.isfinite(still).all() and np.isfinite(moving).all()
    assert not np.allclose(still,moving)
    assert len(moving) == 342


def test_temporal_insufficient_decodes(monkeypatch):
    monkeypatch.setattr("spai_mini.sequence.burst",lambda path,t:None)
    assert temporal_features("dummy",[1,2,3]) is None


def test_no_motion_for_small_or_clear_sample(monkeypatch):
    monkeypatch.setattr("spai_mini.media_review.load_rule", lambda _: (dict(weak=.1, strong=.5), {}))
    monkeypatch.setattr("spai_mini.media_review.video_adapter", lambda: (dict(weak=.1, strong=.5), {}))
    monkeypatch.setattr("spai_mini.media_review.load_sequence_model", lambda: dict(strong=.5))
    def forbidden(*args):
        pytest.fail("Should not decode more frames here")
    monkeypatch.setattr("spai_mini.media_review.temporal_features",forbidden)
    two=review_clip("dummy",[Frame(0,.1,False),Frame(1,-.3,False)])
    assert two.title=="Leans real" and "Too few" in two.note
    strong=review_clip("dummy",[Frame(i,.8,False) for i in range(5)])
    assert strong.title=="Likely AI-generated" and "sampled frames" in strong.note


def test_fallback_labels_weak_results(monkeypatch):
    monkeypatch.setattr("spai_mini.media_review.load_rule", lambda _: (dict(weak=.1, strong=.5), {}))
    monkeypatch.setattr("spai_mini.media_review.video_adapter", lambda: (dict(weak=.1, strong=.5), {}))
    monkeypatch.setattr("spai_mini.media_review.load_sequence_model", lambda: dict(strong=.5))
    monkeypatch.setattr("spai_mini.media_review.temporal_features",lambda *args:None)
    record=review_clip("dummy",[Frame(i,-.1,False) for i in range(4)])
    assert record.strength=="Low confidence" and "could not be read" in record.note
    assert record.title=="Leans real"


@pytest.mark.skipif(not Path("verified/sequence/classifier.npz").is_file(), reason="Requires local verified/sequence/classifier.npz")
def test_batch_parity_and_strong_prior_protection():
    model=load_sequence_model()
    visual=model["visual_center"]
    motion=model["motion_center"]
    old=np.array([-.95,.82,.05,-.04,-.03])
    counts=np.array([7,7,7,7,1])
    scores,kept=sequence_scores(np.tile(visual,(5,1)),np.tile(motion,(5,1)),old,counts,model)
    assert kept.tolist()==[True,True,False,False,True]
    assert np.allclose(scores[kept],old[kept])
    for i in range(len(old)):
        single,_=sequence_scores(visual,motion,old[i],counts[i],model)
        assert single[0]==pytest.approx(scores[i],abs=1e-6)
    with pytest.raises(ValueError):
        sequence_scores(visual,motion,old,counts,model)


def test_pooled_features_and_order():
    x=np.random.default_rng(123).normal(size=(7,1028))
    vec=pooled_features(x)
    assert vec.shape==(3084,)
    assert np.allclose(vec,pooled_features(x[::-1]))
    assert np.allclose(vec[:1028],x.mean(0))
