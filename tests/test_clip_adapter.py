"""Guard against leakage, source confusion and accidentally forced verdicts."""
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from scripts.train_video_adapter import check_groups,unpack
from spai_mini.clip_adapter import screenshot_verdict
from spai_mini.video_views import distinct_samples
from spai_mini.media_review import video_adapter


def test_duplicate_video_or_frame_detected():
    a=dict(id="a",source_id="MSVD/x",sha256="a",thumb=np.zeros((2,24,24)),split="train")
    b=dict(id="b",source_id="youtube/x",sha256="b",thumb=np.ones((1,24,24))*80,split="test")
    with pytest.raises(ValueError,match="source_id"):
        check_groups([a,b])
    b["source_id"]="youtube/y"
    check_groups([a,b])
    b["thumb"]*=0
    with pytest.raises(ValueError,match="matching frames"):
        check_groups([a,b])


def test_single_source_weight_does_not_grow_with_frame_count():
    examples=[dict(x=np.zeros((n,3,4)),label=i) for i,n in enumerate((2,7))]
    x,y,w=unpack(examples)
    assert w[y==0].sum()==pytest.approx(w[y==1].sum())


def test_screenshot_guard_symmetric_and_only_applies_to_weak_split():
    vals=np.array([[.1,.2,-.4],[-.1,-.2,.4],[.4,.2,-.1],[-.1,-.2,-.4]])
    old=np.array([-.9,.9,-.9,.9])
    result,changed=screenshot_verdict(old,vals,.2)
    assert np.allclose(result,[-.9,.9,.4,-.1])
    assert changed.tolist()==[True,True,False,False]


def test_repeat_near_identical_frames_are_one_vote():
    frames=[(i,Image.new("L",(150,150),v)) for i,v in enumerate([40,41,80,40])]
    assert [t for t,_,_ in distinct_samples(frames,lambda _: (True,False))]==[0,2]


@pytest.mark.skipif(not Path("verified/youtube/rule.json").is_file(), reason="Requires local verified/youtube/rule.json")
def test_installed_mix_and_calibration():
    spec,model=video_adapter()
    assert 0.<spec["mix"]<=1.
    assert model["beta"].shape==(1028,)
    assert np.mean(spec["cal_fpr"])<=.15
    assert np.mean(spec["sim_fpr"])<=.13
