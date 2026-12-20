"""Media verdict, clip aggregation, upload and calibration regressions."""
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image
import torch

from spai_mini.media_review import Frame, conclude, video_samples, score_frame, usable
from spai_mini.media_ui import photo_result, clip_result, render
from spai_mini.media_model import describe, regions
from scripts.fit_media import fit, predict, cutoffs


def test_upload_placeholders_and_blank():
    assert "Ready to check" in photo_result(None,None,False)
    assert "Ready to check" in clip_result(None,None)
    for im in (Image.new("RGB",(1920,1080),"white"), Image.new("RGB",(21,20))):
        assert "Insufficient detail" in photo_result(None,im,False)
    assert "Unable to analyze" in clip_result(None,"missing.mp4")


def test_real_ai_and_split_votes(monkeypatch):
    monkeypatch.setattr("spai_mini.media_review.load_rule", lambda _: (dict(weak=.1,strong=.4),{}))
    monkeypatch.setattr("spai_mini.media_review.video_adapter", lambda: (dict(weak=.1,strong=.4),{}))
    real = Frame(0.,-1.,False)
    fake = Frame(1.,.75,False)
    assert conclude([real],"photo","").title == "Likely real"
    assert conclude([fake],"photo","").title == "Likely AI-generated"
    assert conclude([Frame(0.,.01,False)],"photo","").strength=="Low confidence"
    assert conclude([Frame(0.,-.01,False)],"photo","").title=="Leans real"
    result = conclude([real,real,fake],"video","",True)
    assert result.strength=="Low confidence" and "disagree" in result.note
    assert "2 of 3" in render(result)
    assert "No verdict" in render(conclude([],"video","",True))


def test_frame_sampling(tmp_path):
    path = tmp_path/"test clip.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-f","lavfi",
                    "-i","testsrc2=size=192x128:rate=10:duration=3",
                    "-c:v","libx264","-pix_fmt","yuv420p",str(path)],check=True,timeout=20)
    frames = list(video_samples(path))
    assert len(frames)==7
    assert frames[0][0] < .5 and frames[-1][0] > 2.5
    assert all(usable(im)[0] for _,im in frames)
    path.write_bytes(b"bad video")
    assert "Unable to analyze" in clip_result(None,str(path))


def test_calibration_preserves_orientation():
    x=np.random.default_rng(41).normal(size=(80,5,4))
    labels=np.arange(80)%2
    x[:,:,0]+=labels[:,None]*4
    weights=[6,2,2,1,1]
    model=fit(x, labels, weights,.5)
    scores=predict(x,model)
    rule=cutoffs(labels,scores,weights,.13)
    assert rule["calibration_fpr"][0]<=.09
    assert np.mean((scores>=rule["threshold"])==labels[:,None])>.85


@pytest.mark.skipif(not Path("verified/media/settings.json").exists(), reason="needs installed media model")
def test_image_decision_matches_image_features():
    import app
    from spai_mini.media_review import decision_values
    model=app.get_detector("v2_verified")
    im=Image.fromarray(np.random.default_rng(11).integers(0,256,(270,420,3),dtype=np.uint8))
    crops,count=regions(im)
    assert count==16
    dev=next(model.parameters()).device
    feats=describe(model,torch.from_numpy(crops[None]).to(dev))
    for mode in ["photo","video"]:
        expected=decision_values(feats,mode)[0]
        frame=score_frame(model,im,mode)
        assert frame.score==pytest.approx(expected,abs=1e-4)
        assert "Verdict" in photo_result(model,im,mode=="video")
