"""Unit tests for scripts/build_realworld_set.py."""

from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from scripts.build_realworld_set import (
    CSV_COLUMNS,
    assign_calib_or_test,
    ensure_realworld_dirs,
    extract_frames_from_videos,
    resolve_ffmpeg_exe,
    scan_realworld,
    sync_legacy_youtube,
    write_realworld_csvs,
)


def _write_dummy_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (96, 96), color=color)
    img.save(path, format="JPEG", quality=90)


def test_file_hash_split_deterministic_and_invariant(tmp_path: Path) -> None:
    img_a = tmp_path / "img_a.jpg"
    img_a_renamed = tmp_path / "nested" / "renamed_a.jpg"
    _write_dummy_image(img_a, (12, 34, 56))
    img_a_renamed.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_a, img_a_renamed)

    s1 = assign_calib_or_test(img_a, calib_frac=0.30)
    s2 = assign_calib_or_test(img_a_renamed, calib_frac=0.30)
    assert s1 in {"calib", "test"}
    assert s1 == s2  # Adding/moving/renaming files preserves hash-based split

    # Over 200 distinct images, ~30% land in calib
    calib_cnt = 0
    for i in range(200):
        p = tmp_path / f"sample_{i:03d}.jpg"
        _write_dummy_image(p, ((i * 7) % 256, (i * 19) % 256, (i * 43) % 256))
        if assign_calib_or_test(p, calib_frac=0.30) == "calib":
            calib_cnt += 1
    assert 35 <= calib_cnt <= 85


def test_scan_realworld_counts_warnings_and_csvs(tmp_path: Path) -> None:
    rw = tmp_path / "data" / "realworld"
    ensure_realworld_dirs(rw)

    for i in range(5):
        _write_dummy_image(rw / "mine_real" / f"me_{i}.jpg", (i * 30, 10, 20))
    for i in range(3):
        _write_dummy_image(rw / "youtube" / f"yt_{i}.jpg", (10, i * 40, 30))
    for t_idx, tool in enumerate(["midjourney", "dalle3"]):
        for i in range(4):
            _write_dummy_image(rw / "ai_other" / tool / f"ai_{i}.png", (20, 30, t_idx * 50 + i * 10))

    synced = sync_legacy_youtube(rw)
    assert synced == 3
    # Running again must not double-copy
    assert sync_legacy_youtube(rw) == 0

    rows, stats = scan_realworld(rw, root=tmp_path, calib_frac=0.30)
    assert stats["total_images"] == 16
    assert stats["counts_by_group"]["mine_real"]["total"] == 5
    assert stats["counts_by_group"]["youtube_real"]["total"] == 3
    assert stats["counts_by_group"]["ai_other"]["total"] == 8
    assert stats["counts_by_tool"]["midjourney"]["total"] == 4
    assert stats["needed"]["mine_real"] == 195
    assert stats["needed"]["ai_tools"] == 4

    warnings_text = "\n".join(stats["warnings"])  # type: ignore[arg-type]
    assert "mine_real" in warnings_text
    assert "youtube_real" in warnings_text
    assert "ai_other/midjourney" in warnings_text
    assert "fewer than 6" in warnings_text

    calib_csv, test_csv, all_csv = write_realworld_csvs(rows, tmp_path / "data" / "csv")
    with all_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_COLUMNS
        loaded_rows = list(reader)
    assert len(loaded_rows) == 16
    with calib_csv.open("r", encoding="utf-8") as f:
        c_rows = list(csv.DictReader(f))
    with test_csv.open("r", encoding="utf-8") as f:
        t_rows = list(csv.DictReader(f))
    assert len(c_rows) + len(t_rows) == 16
    assert {r["path"] for r in c_rows}.isdisjoint({r["path"] for r in t_rows})


def test_extract_frames_from_videos(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    yt_dir = tmp_path / "youtube_real"
    videos_dir.mkdir(parents=True, exist_ok=True)
    yt_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = resolve_ffmpeg_exe()
    clip = videos_dir / "sample clip.mp4"
    subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=96x96:d=2.2:r=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )

    counts = extract_frames_from_videos(videos_dir, yt_dir, interval_sec=1.0)
    assert "sample_clip" in counts
    assert counts["sample_clip"] >= 2
    frames = sorted((yt_dir / "sample_clip").glob("*.jpg"))
    assert len(frames) == counts["sample_clip"]
    with Image.open(frames[0]) as im:
        assert im.size == (96, 96)
