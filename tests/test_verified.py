"""Regression tests for the reviewed pipeline. The first group needs no saved models."""
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest
import torch

from spai_mini.config import load_config
from spai_mini.decisions import calibrate, report, strict_cutoff, outcomes
from spai_mini.inference import prepare_crops, predict_image_multicrop
from spai_mini.hybrid import SpectralCNN
from spai_mini.provenance import input_key, validated_cache
from spai_mini.utils import setup_amp
from scripts.build_realworld_set import scan_realworld
from scripts.export_code_bundle import export_bundle
from scripts.verified_v1 import split


def test_no_training_copies_across_splits(tmp_path):
    d=tmp_path/"data/csv"
    d.mkdir(parents=True)
    for key,items in {"test":[("test",1)],"train":[("train",0),("copy",1),("copy2",1)],
                      "val":[("val",1),("duplicate",1)],"mfm_train":[("train",0)]}.items():
        with (d/(key+".csv")).open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["path","label"])
            for name,label in items:
                (tmp_path/name).write_bytes({"copy":b"test","copy2":b"val","duplicate":b"test"}.get(name,name.encode()))
                w.writerow([name,label])
    parts=split(tmp_path,tmp_path)
    assert all(len(parts[k])==1 for k in parts)
    assert parts["train"][0]["path"]=="train"


def test_video_group_respected(tmp_path):
    folder=tmp_path/"youtube_real/video_a"
    folder.mkdir(parents=True)
    for i in range(12):
        Image.new("RGB",(8,8),(i,10,20)).save(folder/f"frame_{i}.png")
    rows,_=scan_realworld(tmp_path,root=tmp_path)
    assert len(rows)==12 and len({r["split"] for r in rows})==1


def test_export_preserves_existing_files(tmp_path):
    d=tmp_path/"output"
    d.mkdir()
    (d/"important.txt").write_text("untouched")
    with pytest.raises(FileExistsError):
        export_bundle(tmp_path,d,tmp_path/"archive.zip")
    assert (d/"important.txt").read_text()=="untouched"
    with pytest.raises(ValueError):
        export_bundle(tmp_path,tmp_path,tmp_path/"archive.zip")


def test_cutoffs_and_unit_counts():
    a=np.full(20,.48)
    assert (a>=strict_cutoff(a)).sum()==0
    a=np.arange(20)/20
    assert (a>=strict_cutoff(a)).sum()==1
    y=np.array([0,0,1,1])
    p=np.array([.2,.3,.6,.9])
    meta=calibrate(y,p)
    stats=report(y,p,meta)
    assert stats["balanced"]["accuracy"]==1
    assert sum(stats["real_row"])==sum(stats["ai_row"])==2
    assert outcomes(np.array([.2,.45,.8]),.4,.5).tolist()==["real","uncertain","fake"]
    with pytest.raises(ValueError):
        calibrate([0,0],[.2,.3])


def test_unique_and_legacy_crops():
    img=Image.new("RGB",(64,64))
    cfg=load_config("configs/v2_detector.yaml")
    assert len(prepare_crops(img,cfg)[1])==1
    cfg=load_config("configs/detector_clean.yaml")
    assert cfg.infer.n_crops==1 and cfg.infer.thresholds_file==""
    assert prepare_crops(Image.new("RGB",(128,64)), cfg)[1]==[(32,0,96,64)]


def test_reordered_scores_and_stale_cache(tmp_path):
    labels=np.array([0,0])
    rows=[{"path":"a"},{"path":"b"}]
    for r in rows:
        (tmp_path/r["path"]).write_text(r["path"])
    path=tmp_path/"tmp.npz"
    k=input_key(tmp_path,rows)
    np.savez(path,cache_key=k,y_prob=np.ones(2),y_true=labels)
    assert validated_cache(path,k,labels)
    assert not validated_cache(path,input_key(tmp_path,rows[::-1]),labels)
    (tmp_path/"a").write_text("changed")
    assert not validated_cache(path,input_key(tmp_path,rows),labels)


@pytest.mark.parametrize("bad",["train.optimizer=adma","model.drop_path=1","model.patch_size=7","aug.blur_p=1.1"])
def test_bad_options(bad):
    with pytest.raises(ValueError):
        load_config(overrides=[bad])


def test_spectral_branch_backward():
    model=SpectralCNN()
    model(torch.rand(2,3,64,64)).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.skipif(not all(Path("verified/v2",f).is_file() for f in ["policy.json","fresh.csv","fresh_predictions.csv"]),reason="Needs local data and trained models")
def test_uploaded_result_matches_frozen_evaluation():
    from app import analyze_image,get_detector_bundle
    detector,cfg,meta=get_detector_bundle("v2_verified")
    dev=next(detector.parameters()).device
    amp,_=setup_amp(dev,cfg.project.amp_dtype)
    with Path("verified/v2/fresh.csv").open() as f:
        row=next(csv.DictReader(f))
    with Path("verified/v2/fresh_predictions.csv").open() as f:
        saved=next(csv.DictReader(f))
    assert row["sha256"]==saved["sha256"]
    with Image.open(row["path"]) as im:
        orig=im.convert("RGB")
    labels,md,*figs=analyze_image(orig,variant="v2_verified")
    result=predict_image_multicrop(detector,orig,cfg,dev,amp)
    assert abs(labels["Fake (AI-Generated)"]-result["prob"])<1e-5
    assert abs(result["prob"]-float(saved["score"]))<.003
    assert len(result["boxes"])==16
    assert "Insufficient detail" in analyze_image(Image.new("RGB",(64,64)),variant="v2_verified")[1]
