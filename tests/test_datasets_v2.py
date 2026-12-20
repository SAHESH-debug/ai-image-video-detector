from pathlib import Path
import pandas as pd
import pytest
from PIL import Image
import io

from scripts.download_datasets_v2 import estimate_jpeg_qf, inspect_image_bytes
from scripts.audit_datasets_v2 import (
    CSV_COLUMNS,
    build_splits_and_csvs,
    compute_and_plot_mean_spectra,
    run_manual_fft_shortcut_check,
    write_audit_report,
)


def test_estimate_jpeg_qf_and_png_distinction():
    im = Image.new("RGB", (64, 64), (120, 80, 200))
    buf_j = io.BytesIO()
    im.save(buf_j, format="JPEG", quality=85)
    fmt_j, w, h, qf_j = inspect_image_bytes(buf_j.getvalue())
    assert fmt_j == "JPEG"
    assert (w, h) == (64, 64)
    assert qf_j is not None and 80.0 <= qf_j <= 90.0

    buf_p = io.BytesIO()
    im.save(buf_p, format="PNG")
    fmt_p, w2, h2, qf_p = inspect_image_bytes(buf_p.getvalue())
    assert fmt_p == "PNG"
    assert (w2, h2) == (64, 64)
    assert qf_p is None


def test_build_splits_preserves_groups_and_balance(tmp_path: Path):
    rows = []
    # 100 CelebA reals, 100 FFHQ reals, 100 SD15 fakes, 100 SFHQ fakes with identity groups
    for i in range(100):
        rows.append(
            dict(
                path=f"f/real/celeba_{i}.jpg",
                label=0,
                domain="faces",
                source="celeba_hq",
                generator="real",
                orig_split="train",
                format="JPEG",
                width=256,
                height=256,
                bytes=1000,
                jpeg_qf=95.0,
                group_id="",
            )
        )
        rows.append(
            dict(
                path=f"f/real/ffhq_{i}.jpg",
                label=0,
                domain="faces",
                source="ffhq_256",
                generator="real",
                orig_split="train" if i < 72 else ("val" if i < 86 else "test"),
                format="PNG",
                width=256,
                height=256,
                bytes=2000,
                jpeg_qf="",
                group_id="",
            )
        )
        rows.append(
            dict(
                path=f"f/fake/sd15_{i}.jpg",
                label=1,
                domain="faces",
                source="openrl_dff",
                generator="face_sd15",
                orig_split="train",
                format="JPEG",
                width=256,
                height=256,
                bytes=1000,
                jpeg_qf=90.0,
                group_id="",
            )
        )
        rows.append(
            dict(
                path=f"f/fake/sfhq_{i}.jpg",
                label=1,
                domain="faces",
                source="sfhq_virtualid_raw",
                generator="face_juggernaut_xl",
                orig_split="train",
                format="JPEG",
                width=256,
                height=256,
                bytes=1000,
                jpeg_qf=95.0,
                group_id=f"id_{i // 10:03d}",
            )
        )
    # Scenes + unseen COCO + MFM filler
    for i in range(120):
        sp = "train" if i < 80 else ("val" if i < 100 else "test")
        rows.append(
            dict(
                path=f"s/real/nat_{i}.jpg",
                label=0,
                domain="scenes",
                source="imagenet_nature",
                generator="real",
                orig_split=sp,
                format="JPEG",
                width=300,
                height=300,
                bytes=1500,
                jpeg_qf=96.0,
                group_id="",
            )
        )
        rows.append(
            dict(
                path=f"s/fake/adm_{i}.png",
                label=1,
                domain="scenes",
                source="genimage_subset9",
                generator="scene_adm",
                orig_split=sp,
                format="PNG",
                width=256,
                height=256,
                bytes=5000,
                jpeg_qf="",
                group_id="",
            )
        )
    for i in range(60):
        rows.append(
            dict(
                path=f"s/real/coco_{i}.jpg",
                label=0,
                domain="scenes",
                source="coco_val2017",
                generator="real",
                orig_split="unseen",
                format="JPEG",
                width=500,
                height=400,
                bytes=3000,
                jpeg_qf=90.0,
                group_id="",
            )
        )
    # Small/pre-downscaled eren_celeba_real -> must route ONLY to v2_mfm_train
    for i in range(20):
        rows.append(
            dict(
                path=f"f/real/eren_celeb_{i}.jpg",
                label=0,
                domain="faces",
                source="eren_celeba_real",
                generator="real",
                orig_split="train",
                format="JPEG",
                width=120,
                height=160,
                bytes=900,
                jpeg_qf=95.0,
                group_id="",
            )
        )
    # Sub-64px panel -> must be excluded cleanly
    rows.append(
        dict(
            path="f/fake/tiny_collage_sub64.jpg",
            label=1,
            domain="faces",
            source="eren_cropped_faces",
            generator="face_frontier_collage_unseen",
            orig_split="unseen",
            format="JPEG",
            width=48,
            height=52,
            bytes=400,
            jpeg_qf=95.0,
            group_id="",
        )
    )
    for i in range(30):
        rows.append(
            dict(
                path=f"s/real/ti_{i}.jpg",
                label=0,
                domain="scenes",
                source="tiny_imagenet",
                generator="real",
                orig_split="train",
                format="JPEG",
                width=64,
                height=64,
                bytes=500,
                jpeg_qf=75.0,
                group_id="",
            )
        )

    raw_df = pd.DataFrame(rows)
    csv_dir = tmp_path / "csv"
    rw_dir = tmp_path / "realworld"
    (rw_dir / "youtube").mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(rw_dir / "youtube" / "yt_01.jpg")

    splits = build_splits_and_csvs(raw_df, csv_dir, rw_dir, seed=42)
    for k in ("v2_train", "v2_val", "v2_test", "v2_unseen_eval", "v2_unseen", "v2_calib", "v2_mfm_train"):
        assert list(splits[k].columns) == CSV_COLUMNS
        assert (csv_dir / f"{k}.csv").exists()

    # COCO must remain 100% in v2_unseen / v2_unseen_eval and never in v2_calib or train/val/test
    assert "coco_val2017" not in set(splits["v2_calib"]["source"])
    assert (splits["v2_unseen"]["source"] == "coco_val2017").sum() == 60
    # Sub-64px images excluded and eren_celeba_real kept MFM-only
    for k in ("v2_train", "v2_val", "v2_test", "v2_unseen"):
        assert "eren_celeba_real" not in set(splits[k]["source"])
        assert "f/fake/tiny_collage_sub64.jpg" not in set(splits[k]["path"])
    assert "eren_celeba_real" in set(splits["v2_mfm_train"]["source"])

    # No path overlap across train / val / test / unseen / calib
    seen = {}
    for k in ("v2_train", "v2_val", "v2_test", "v2_unseen_eval", "v2_calib"):
        for p in splits[k]["path"]:
            assert p not in seen, f"Duplicate path {p} in {k} and {seen[p]}"
            seen[p] = k

    # Check domain real/fake balance in train
    tr = splits["v2_train"]
    for dom in ("faces", "scenes"):
        sub = tr[tr["domain"] == dom]
        assert (sub["label"] == 0).sum() == (sub["label"] == 1).sum() > 0

    # Check group_id integrity for SFHQ across train/val/test
    g_map = raw_df.set_index("path")["group_id"].to_dict()
    split_groups = {}
    for k in ("v2_train", "v2_val", "v2_test"):
        for p in splits[k]["path"]:
            gid = g_map.get(p, "")
            if gid:
                if gid in split_groups:
                    assert split_groups[gid] == k, f"Group {gid} leaked between {split_groups[gid]} and {k}"
                split_groups[gid] = k

    # Check MFM has no fakes and includes tiny_imagenet
    mfm = splits["v2_mfm_train"]
    assert (mfm["label"] == 0).all()
    assert "tiny_imagenet" in set(mfm["source"])


def test_shortcut_check_and_mean_spectra_pipeline(tmp_path: Path):
    import numpy as np

    rng = np.random.default_rng(7)
    rows = []
    for dom in ("faces", "scenes"):
        for lbl in (0, 1):
            for i in range(60):
                p = tmp_path / f"{dom}_{lbl}_{i}.png"
                if lbl == 0:
                    arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                else:
                    # Stronger low-pass bias so log-FFT distinguishes synthetic real vs fake cleanly
                    base = np.linspace(40, 210, 64, dtype=np.float32)[None, :, None]
                    noise = rng.normal(0, 5, size=(64, 64, 3))
                    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(p)
                rows.append(
                    dict(
                        path=str(p),
                        label=lbl,
                        domain=dom,
                        source="src_a" if dom == "faces" else "src_b",
                        generator="real" if lbl == 0 else f"{dom}_gen",
                        orig_split="train",
                        format="PNG",
                        width=64,
                        height=64,
                        bytes=1024,
                        jpeg_qf="",
                        group_id="",
                    )
                )
    raw_df = pd.DataFrame(rows)
    splits = build_splits_and_csvs(raw_df, tmp_path / "csv", tmp_path / "rw", seed=42)
    tr_all = pd.concat([splits["v2_train"], splits["v2_val"], splits["v2_test"]], ignore_index=True)

    sc_faces = run_manual_fft_shortcut_check(tr_all, raw_df, "faces", max_per_class=60, seed=42)
    sc_scenes = run_manual_fft_shortcut_check(tr_all, raw_df, "scenes", max_per_class=60, seed=42)
    assert sc_faces["auc"] > 0.85
    assert sc_scenes["auc"] > 0.85

    yt_p = tmp_path / "yt_01.jpg"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(yt_p)
    means = compute_and_plot_mean_spectra(tr_all, [yt_p], tmp_path / "figs", max_samples=50)
    assert "faces_real" in means and "scenes_fake" in means and "youtube_real" in means
    assert (tmp_path / "figs" / "v2_mean_spectra_domains.png").exists()
    assert (tmp_path / "figs" / "v2_radial_spectra_profile.png").exists()

    rep = tmp_path / "audit.md"
    write_audit_report(rep, raw_df, splits, {"faces": sc_faces, "scenes": sc_scenes})
    text = rep.read_text(encoding="utf-8")
    assert "v2_train" in text and "ALERT" in text
    assert "3B. Complete Per-Source & Per-Generator Audit" in text
