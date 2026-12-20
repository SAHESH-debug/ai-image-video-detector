"""Build data/csv/realworld_{calib,test,all}.csv from data/realworld/ layout.

Expected folder layout under ``data/realworld/``:
    mine_real/       -- user photos of real people/scenes (label=0)
    youtube_real/    -- frames from YouTube/online videos (label=0)
    ai_other/<tool>/ -- AI images grouped by generator/tool (label=1, >= 6 tools)
    videos/          -- optional source videos; frames extracted at 1 frame / N sec

Split rule:
    Deterministic per-file SHA-256 hash: 30% calibration (threshold selection only)
    and 70% test (reporting only, never used for training, tuning, or thresholds).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
CSV_COLUMNS = ["path", "label", "domain", "source", "generator", "split"]


def resolve_ffmpeg_exe() -> str:
    """Locate an ffmpeg binary from PATH or bundled imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg executable not found on PATH and imageio-ffmpeg is unavailable."
        ) from exc


def file_sha256_fraction(path: Path) -> float:
    """Return a deterministic uniform scalar in [0, 1) from a file's SHA-256 digest."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    digest = hasher.digest()
    numerator = int.from_bytes(digest[:8], "big")
    return numerator / float(1 << 64)


def assign_calib_or_test(path: Path, calib_frac: float = 0.30) -> str:
    """Assign 'calib' or 'test' deterministically via file SHA-256 hash."""
    if not 0.0 <= calib_frac <= 1.0:
        raise ValueError(f"calib_frac must be in [0, 1], got {calib_frac}")
    return "calib" if file_sha256_fraction(path) < calib_frac else "test"


def ensure_realworld_dirs(realworld_dir: Path) -> None:
    """Create the canonical data/realworld/ subdirectories if they do not exist."""
    for sub in ("mine_real", "youtube_real", "ai_other", "videos"):
        (realworld_dir / sub).mkdir(parents=True, exist_ok=True)


def sync_legacy_youtube(realworld_dir: Path) -> int:
    """Copy images from legacy ``youtube/`` into ``youtube_real/user_samples/`` once."""
    legacy_dir = realworld_dir / "youtube"
    if not legacy_dir.exists():
        return 0
    legacy_imgs = sorted(
        p for p in legacy_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not legacy_imgs:
        return 0

    dst_dir = realworld_dir / "youtube_real" / "user_samples"
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for src in legacy_imgs:
        dst = dst_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied += 1
    return copied


def _sanitize_video_id(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return cleaned or "video"


def extract_frames_from_videos(
    videos_dir: Path,
    youtube_real_dir: Path,
    interval_sec: float = 5.0,
    overwrite: bool = False,
) -> dict[str, int]:
    """Extract 1 frame every ``interval_sec`` seconds from each video under ``videos_dir``."""
    if interval_sec <= 0:
        raise ValueError(f"interval_sec must be > 0, got {interval_sec}")
    if not videos_dir.exists():
        return {}

    videos = sorted(
        p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        return {}

    ffmpeg_exe = resolve_ffmpeg_exe()
    results: dict[str, int] = {}
    for video_path in videos:
        video_id = _sanitize_video_id(video_path.stem)
        if video_path.parent != videos_dir or sum(_sanitize_video_id(v.stem).lower()==video_id.lower() for v in videos)>1:
            video_id += "_" + hashlib.sha256(video_path.relative_to(videos_dir).as_posix().encode()).hexdigest()[:12]
        out_dir = youtube_real_dir / video_id
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(
            p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if existing and not overwrite:
            results[video_id] = len(existing)
            continue

        if overwrite:
            for old in existing:
                if old.stem.startswith("frame_") and old.stem[6:].isdigit():
                    old.unlink()

        fps_expr = f"fps=1/{interval_sec:g}"
        out_pattern = str(out_dir / "frame_%05d.jpg")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            fps_expr,
            "-q:v",
            "2",
            out_pattern,
        ]
        subprocess.run(cmd, check=True)
        extracted = sorted(
            p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        results[video_id] = len(extracted)
    return results


def _format_rel_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _collect_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def scan_realworld(
    realworld_dir: Path,
    root: Path = ROOT,
    calib_frac: float = 0.30,
    min_group: int = 200,
    min_tools: int = 6,
    min_per_tool: int = 30,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Scan ``data/realworld/`` folders, split by file hash, and compile counts/warnings."""
    rows: list[dict[str, object]] = []
    counts_by_group: dict[str, dict[str, int]] = {
        "mine_real": {"total": 0, "calib": 0, "test": 0},
        "youtube_real": {"total": 0, "calib": 0, "test": 0},
        "ai_other": {"total": 0, "calib": 0, "test": 0},
    }
    counts_by_tool: dict[str, dict[str, int]] = {}
    counts_by_yt_sub: dict[str, int] = {}
    warnings: list[str] = []

    # 1. mine_real (label=0)
    mine_dir = realworld_dir / "mine_real"
    for p in _collect_images(mine_dir):
        split = assign_calib_or_test(p, calib_frac=calib_frac)
        rows.append(
            {
                "path": _format_rel_path(p, root),
                "label": 0,
                "domain": "realworld",
                "source": "mine_real",
                "generator": "real",
                "split": split,
            }
        )
        counts_by_group["mine_real"]["total"] += 1
        counts_by_group["mine_real"][split] += 1

    # 2. youtube_real (label=0)
    yt_dir = realworld_dir / "youtube_real"
    for p in _collect_images(yt_dir):
        rel_sub = p.relative_to(yt_dir)
        # All frames of the same source video stay in one split.
        if len(rel_sub.parts) > 1:
            group = hashlib.sha256(rel_sub.parts[0].encode()).digest()
            split = "calib" if int.from_bytes(group[:8], "big") / 2**64 < calib_frac else "test"
        else:
            split = assign_calib_or_test(p, calib_frac=calib_frac)
        sub_name = rel_sub.parts[0] if len(rel_sub.parts) > 1 else "(root)"
        counts_by_yt_sub[sub_name] = counts_by_yt_sub.get(sub_name, 0) + 1
        rows.append(
            {
                "path": _format_rel_path(p, root),
                "label": 0,
                "domain": "realworld",
                "source": "youtube_real",
                "generator": "real",
                "split": split,
            }
        )
        counts_by_group["youtube_real"]["total"] += 1
        counts_by_group["youtube_real"][split] += 1

    # 3. ai_other/<tool>/ (label=1)
    ai_dir = realworld_dir / "ai_other"
    if ai_dir.exists():
        loose_imgs = sorted(
            p for p in ai_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if loose_imgs:
            warnings.append(
                f"ai_other/ contains {len(loose_imgs)} image(s) outside <tool>/ subdirectories; "
                "move them into ai_other/<tool>/ for clean per-tool breakdown."
            )
            counts_by_tool["unknown_tool"] = {"total": 0, "calib": 0, "test": 0}
            for p in loose_imgs:
                split = assign_calib_or_test(p, calib_frac=calib_frac)
                rows.append(
                    {
                        "path": _format_rel_path(p, root),
                        "label": 1,
                        "domain": "realworld",
                        "source": "ai_other/unknown_tool",
                        "generator": "unknown_tool",
                        "split": split,
                    }
                )
                counts_by_tool["unknown_tool"]["total"] += 1
                counts_by_tool["unknown_tool"][split] += 1
                counts_by_group["ai_other"]["total"] += 1
                counts_by_group["ai_other"][split] += 1

        tool_dirs = sorted(d for d in ai_dir.iterdir() if d.is_dir())
        for tool_dir in tool_dirs:
            tool = tool_dir.name
            tool_imgs = _collect_images(tool_dir)
            counts_by_tool[tool] = {"total": 0, "calib": 0, "test": 0}
            for p in tool_imgs:
                split = assign_calib_or_test(p, calib_frac=calib_frac)
                rows.append(
                    {
                        "path": _format_rel_path(p, root),
                        "label": 1,
                        "domain": "realworld",
                        "source": f"ai_other/{tool}",
                        "generator": tool,
                        "split": split,
                    }
                )
                counts_by_tool[tool]["total"] += 1
                counts_by_tool[tool][split] += 1
                counts_by_group["ai_other"]["total"] += 1
                counts_by_group["ai_other"][split] += 1

    videos_dir = realworld_dir / "videos"
    video_files = (
        sorted(p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if videos_dir.exists()
        else []
    )
    legacy_yt_dir = realworld_dir / "youtube"
    legacy_yt_count = len(_collect_images(legacy_yt_dir))

    # Build warnings & shortage summary
    for grp in ("mine_real", "youtube_real", "ai_other"):
        tot = counts_by_group[grp]["total"]
        if tot < min_group:
            warnings.append(
                f"Group '{grp}' has {tot} image(s), fewer than required {min_group} "
                f"(add {min_group - tot} more)."
            )

    named_tools = [t for t in counts_by_tool if t != "unknown_tool"]
    if len(named_tools) < min_tools:
        warnings.append(
            f"ai_other/ has {len(named_tools)} tool folder(s), fewer than {min_tools} "
            f"(add {min_tools - len(named_tools)} more tool folder(s))."
        )

    for tool, tc in counts_by_tool.items():
        if tc["total"] < min_per_tool:
            warnings.append(
                f"Tool 'ai_other/{tool}' has {tc['total']} image(s), fewer than {min_per_tool} "
                f"(add {min_per_tool - tc['total']} more)."
            )

    stats: dict[str, object] = {
        "counts_by_group": counts_by_group,
        "counts_by_tool": counts_by_tool,
        "counts_by_youtube_subdir": counts_by_yt_sub,
        "video_count": len(video_files),
        "legacy_youtube_count": legacy_yt_count,
        "total_images": len(rows),
        "calib_images": sum(1 for r in rows if r["split"] == "calib"),
        "test_images": sum(1 for r in rows if r["split"] == "test"),
        "warnings": warnings,
        "needed": {
            "mine_real": max(0, min_group - counts_by_group["mine_real"]["total"]),
            "youtube_real": max(0, min_group - counts_by_group["youtube_real"]["total"]),
            "ai_other": max(0, min_group - counts_by_group["ai_other"]["total"]),
            "ai_tools": max(0, min_tools - len(named_tools)),
        },
    }
    return rows, stats


def write_realworld_csvs(
    rows: list[dict[str, object]],
    csv_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write ``realworld_calib.csv``, ``realworld_test.csv``, and ``realworld_all.csv``."""
    csv_dir.mkdir(parents=True, exist_ok=True)
    calib_rows = [r for r in rows if r["split"] == "calib"]
    test_rows = [r for r in rows if r["split"] == "test"]

    def _dump(out_path: Path, data: list[dict[str, object]]) -> None:
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(data)

    calib_path = csv_dir / "realworld_calib.csv"
    test_path = csv_dir / "realworld_test.csv"
    all_path = csv_dir / "realworld_all.csv"
    _dump(calib_path, calib_rows)
    _dump(test_path, test_rows)
    _dump(all_path, rows)
    return calib_path, test_path, all_path


def format_report(stats: dict[str, object], realworld_dir: Path) -> str:
    """Format a human-readable summary table of real-world counts and warnings."""
    lines: list[str] = []
    lines.append(f"Real-world dataset scan: {realworld_dir}")
    lines.append("-" * 68)
    lines.append(f"{'Group / Folder':<30} {'Total':>7} {'Calib':>7} {'Test':>7} {'Target':>8}")
    lines.append("-" * 68)

    groups = stats["counts_by_group"]  # type: ignore[index]
    for grp in ("mine_real", "youtube_real", "ai_other"):
        c = groups[grp]
        lines.append(f"{grp:<30} {c['total']:>7} {c['calib']:>7} {c['test']:>7} {200:>8}")

    yt_subs = stats["counts_by_youtube_subdir"]  # type: ignore[index]
    if yt_subs:
        lines.append("-" * 68)
        lines.append("youtube_real subfolders:")
        for sub, cnt in sorted(yt_subs.items()):
            lines.append(f"  {sub:<28} {cnt:>7}")

    tools = stats["counts_by_tool"]  # type: ignore[index]
    if tools:
        lines.append("-" * 68)
        lines.append("ai_other per-tool breakdown (target >= 30 each, >= 6 tools):")
        for tool, tc in sorted(tools.items()):
            lines.append(f"  ai_other/{tool:<19} {tc['total']:>7} {tc['calib']:>7} {tc['test']:>7} {30:>8}")

    lines.append("-" * 68)
    lines.append(
        f"Total realworld images: {stats['total_images']} "
        f"(calib={stats['calib_images']}, test={stats['test_images']}); "
        f"videos/={stats['video_count']}, legacy youtube/={stats['legacy_youtube_count']}"
    )

    warnings: list[str] = stats["warnings"]  # type: ignore[assignment]
    if warnings:
        lines.append("")
        lines.append("WARNINGS:")
        for w in warnings:
            lines.append(f"  [!] {w}")
    else:
        lines.append("All group and per-tool minimum counts satisfied.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build realworld_calib/test CSVs and extract video frames.")
    parser.add_argument("--realworld-dir", type=Path, default=ROOT / "data" / "realworld")
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "data" / "csv")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between extracted video frames.")
    parser.add_argument("--calib-frac", type=float, default=0.30, help="Fraction assigned to calib by file hash.")
    parser.add_argument("--overwrite-frames", action="store_true", help="Re-extract existing video frame folders.")
    parser.add_argument("--no-sync-legacy", action="store_true", help="Do not copy legacy youtube/ into youtube_real/.")
    args = parser.parse_args()

    ensure_realworld_dirs(args.realworld_dir)
    if not args.no_sync_legacy:
        copied = sync_legacy_youtube(args.realworld_dir)
        if copied > 0:
            print(f"Synced {copied} legacy image(s) from youtube/ to youtube_real/user_samples/")

    extracted = extract_frames_from_videos(
        args.realworld_dir / "videos",
        args.realworld_dir / "youtube_real",
        interval_sec=args.interval,
        overwrite=args.overwrite_frames,
    )
    if extracted:
        print(f"Video frames available under youtube_real/: {extracted}")

    rows, stats = scan_realworld(args.realworld_dir, root=ROOT, calib_frac=args.calib_frac)
    calib_path, test_path, all_path = write_realworld_csvs(rows, args.csv_dir)
    print(format_report(stats, args.realworld_dir))
    print(f"Wrote: {calib_path.as_posix()}, {test_path.as_posix()}, {all_path.as_posix()}")


if __name__ == "__main__":
    main()
