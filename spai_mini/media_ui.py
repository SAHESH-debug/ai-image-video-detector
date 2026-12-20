"""Presentation and callbacks for the local media checker."""
from __future__ import annotations
from html import escape
import subprocess
from PIL import ImageOps
from .media_review import Review, conclude, score_frame, video_samples, usable, check_weak_reversal, review_clip
from .video_views import distinct_samples
from .preprocess import apply_pil_jpeg

LOGO = """<svg width="35" height="35" viewBox="0 0 36 36" fill="none" aria-hidden="true">
<rect width="36" height="36" rx="11" fill="#12655c"/>
<path d="M7 18h2m2-5v10m5-15v20m5-16v12m5-9v6m3-3h1" stroke="#c2f8de" stroke-width="2.5" stroke-linecap="round"/></svg>"""
HEADER = f"""<header class="mr-brand"><div>{LOGO}<b>mini-SPAI</b><span>Media checker</span></div>
<div class="mr-local"><i></i> Local processing</div></header>"""
INTRO = """<div class="mr-intro"><h1>Real or AI-generated?</h1>
<p>Choose where your image came from to use the right detector.</p></div>"""
FOOT = """<div class="mr-foot">Experimental detector. A single screenshot cannot show motion.
For important decisions, verify the source of the recording.</div>"""


def idle(message="Upload a file, then choose Analyze to see the result."):
    return f"""<section class="mr-card mr-idle" aria-live="polite">
    <div class="mr-kicker">Verdict</div>
    <div class="mr-wait">
    <svg viewBox="0 0 112 88" width="112" height="88" fill="none" aria-hidden="true">
    <circle cx="56" cy="44" r="38" fill="currentColor" opacity=".07"/>
    <g stroke="currentColor" stroke-width="2.5" stroke-linecap="round">
    <path d="M25 32V20h12m38 0h12v12M25 56v12h12m38 0h12V56"/>
    <path d="M29 44h10l5-9 7 21 7-27 6 20 6-9 4 4h9"/></g></svg>
    <h2>Ready to check</h2><p>{escape(message)}</p></div></section>"""


def render(result: Review):
    rollout = ""
    if len(result.frames) > 1:
        parts = []
        for frame in result.frames:
            kind = "ai" if frame.score >= 0 else "real"
            label = "AI" if kind=="ai" else "Real"
            parts.append(f'<div class="mr-chip mr-{kind}"><b>{label}</b><small>{frame.time:.1f}s</small></div>')
        rollout = '<div class="mr-strip">' + "".join(parts) + '</div>'
    return f"""<section aria-live="polite" class="mr-card mr-{result.kind}">
    <div class="mr-kicker">Verdict</div><div class="mr-response">
    <div class="mr-tag">{escape(result.strength)}</div>
    <h2>{escape(result.title)}</h2>
    <p class="mr-summary">{escape(result.summary)}</p>{rollout}
    </div><p class="mr-note">{escape(result.note)}</p></section>"""


def unavailable(message):
    return render(Review("Unable to analyze", "Check upload", "neutral", message,
                         "Please try a different file."))


def photo_result(detector, image, screenshot):
    if image is None:
        return idle("Drop an image here or paste one from the clipboard first.")
    mode = "video" if screenshot else "photo"
    try:
        frame = score_frame(detector, image, mode)
        unstable = False
        if screenshot and frame is not None:
            frame,unstable=check_weak_reversal(detector,image,frame)
            # A second encoding of the same frame can only lower confidence.
            copy = apply_pil_jpeg(ImageOps.exif_transpose(image), 85)
            check = score_frame(detector, copy, mode)
            unstable = unstable or (check is not None and (frame.score >= 0) != (check.score >= 0))
        summary = ("Video frame" if screenshot else "Regular image") + f" · {image.width} × {image.height} px"
        return render(conclude([frame] if frame else [],mode,summary,unstable=unstable))
    except (OSError, ValueError, subprocess.SubprocessError):
        return unavailable("Use a clear JPG or PNG. Crop oversized images to the area you want to check.")


def clip_result(detector, video):
    if not video:
        return idle("Choose a video clip before analyzing.")
    try:
        frames = []
        samples=list(video_samples(video))
        for t, image, _ in distinct_samples(samples,usable):
            frame = score_frame(detector,image,"video",t)
            if frame is not None:
                frames.append(frame)
        if not samples:
            return unavailable("No frames could be decoded. Try exporting the clip as MP4.")
        return render(review_clip(video,frames))
    except (OSError,ValueError,subprocess.SubprocessError):
        return unavailable("The video could not be read. Try a short MP4 or upload a screenshot instead.")


CSS = """
.gradio-container {max-width: 1090px !important; margin:auto !important; padding:0 28px 32px !important;
 --mr-ink:#182c32; --mr-muted:#53696f; --mr-line:#d9e3e3; --mr-bg:#fff; --mr-soft:#f3f7f7;
 --mr-accent:#12655c; --mr-pale:#e2f4ee; font-family:'Segoe UI',Arial,sans-serif !important;}
body, gradio-app, .gradio-container {background:#f6f9f9 !important}
.dark .gradio-container, body.dark, body:has(.dark), gradio-app:has(.dark), .dark gradio-app {background:#101c21 !important; --mr-ink:#eef6f3; --mr-muted:#a7babc;
 --mr-line:#32464b; --mr-bg:#18282e; --mr-soft:#1e3439; --mr-accent:#79e1c5; --mr-pale:#213f3a}
.mr-brand,.mr-brand>div,.mr-local,.mr-wait {display:flex;align-items:center}
.mr-brand {justify-content:space-between; height:64px; border-bottom:1px solid var(--mr-line);color:var(--mr-ink)}
.mr-brand>div {gap:11px}
.mr-brand b {font-size:21px;letter-spacing:-.8px}
.mr-brand span {font-size:14px;color:var(--mr-muted);border-left:1px solid var(--mr-line);padding-left:13px;margin-left:3px}
.mr-local {font-size:13px; color:var(--mr-accent);font-weight:600}
.mr-local i {width:7px;height:7px;background:#18a77f;border-radius:100%;box-shadow:0 0 0 4px var(--mr-pale)}
.mr-intro {padding:3px 0 0}
.mr-intro h1,.mr-card h2 {color:var(--mr-ink); font-size:clamp(29px,3vw,38px); font-weight:680;letter-spacing:-1.4px;line-height:1.16;margin:0}
.mr-intro p,.mr-card p,.mr-foot {color:var(--mr-muted);font-size:15px;line-height:1.5;margin:7px 0 0}
.mr-grid {align-items:stretch;gap:22px !important}
.mr-input,.mr-card {box-sizing:border-box;padding:21px 24px;background:var(--mr-bg);border:1px solid var(--mr-line);
 border-radius:19px;box-shadow:0 4px 12px #16383306}

.mr-input {gap:15px !important}
.mr-guide h2 {font-size:19px;line-height:1.3;color:var(--mr-ink);margin:0;letter-spacing:-.4px}
.mr-guide p {color:var(--mr-muted);font-size:14px;line-height:1.45;margin:5px 0 0}
#mr-sources .tabitem {padding:18px 0 0 !important;border:0 !important;box-shadow:none !important}
#mr-sources .tab-nav {border-color:var(--mr-line);box-shadow:none}
#mr-sources .tab-nav button {font-size:16px;padding:6px 15px 12px;font-weight:600;color:var(--mr-muted)}
#mr-sources .tab-nav button.selected {color:var(--mr-accent);border-color:var(--mr-accent)}
#mr-clip,#mr-lab {background:var(--mr-bg);border:1px solid var(--mr-line);border-radius:12px;box-shadow:none}
#mr-clip .mr-grid {padding-top:12px}
.mr-input .mr-upload {border:1px dashed #8eaeb0 !important; background:var(--mr-soft);border-radius:13px !important}
.mr-input .mr-action {background:#12655c !important;color:white !important;border:0 !important;
 font-size:16px;font-weight:600; min-height:47px;border-radius:11px;box-shadow:none}
.mr-input .mr-action:hover {background:#0c5048 !important}
.gradio-container .html-container, .mr-result, .mr-result > div {padding:0 !important}
.mr-result {background:transparent !important;border:none !important;overflow:visible}
.mr-result, .mr-result > div:not(.wrap) {height:100%}
.mr-card {display:flex;flex-direction:column;min-height:418px;height:100%;justify-content:space-between; padding:26px 28px}
.mr-kicker {font-size:13px;letter-spacing:1.7px;color:var(--mr-muted);font-weight:700;text-transform:uppercase}
.mr-wait {flex-direction:column;justify-content:center;flex:1;text-align:center;color:var(--mr-accent);padding-bottom:16px}
.mr-wait h2 {font-size:24px;letter-spacing:-.6px;margin-top:13px}
.mr-wait p {max-width:270px}
.mr-response {padding:28px 0;overflow-wrap:anywhere}
.mr-response h2 {font-size:clamp(34px,3.4vw,47px);letter-spacing:-1.6px;color:var(--mr-accent);margin-top:12px}
.mr-tag {display:inline-block;background:var(--mr-pale);color:var(--mr-accent);padding:6px 12px;border-radius:20px;font-size:13px;font-weight:650}
.mr-ai {--mr-accent:#854214; --mr-pale:#ffeddb}
.dark .mr-ai {--mr-accent:#ffbf85;--mr-pale:#543526}
.mr-neutral {--mr-accent:var(--mr-muted);--mr-pale:var(--mr-soft)}
.mr-card p.mr-note {border-top:1px solid var(--mr-line);padding-top:18px;font-size:14px}
.mr-strip {display:grid;grid-template-columns:repeat(auto-fit,minmax(42px,1fr));gap:5px;margin-top:24px}
.mr-chip {background:var(--mr-pale);color:var(--mr-accent);padding:8px 1px;border-radius:8px;text-align:center;font-size:13px}
.mr-real {--mr-accent:#12655c;--mr-pale:#e2f4ee}
.dark .mr-real {--mr-accent:#79e1c5;--mr-pale:#213f3a}
.mr-chip small {display:block;font-size:11px;margin-top:3px}

.mr-foot {margin:1px 2px;font-size:13px}
@media(max-width:780px) {
 .gradio-container {padding:0 14px 20px !important}
 .mr-brand span {display:none}
 #mr-sources .tab-nav button {font-size:14px;padding:6px 9px 10px}
 .mr-brand {height:60px}
 .mr-card {min-height:225px;padding:19px}
 .mr-wait svg {height:52px}
 .mr-input {padding:16px}
 .mr-grid {gap:14px !important}
 .mr-response h2 {font-size:32px}
 .mr-intro {padding-top:4px}
}
"""
