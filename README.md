# AI Image & Video Detector

An experimental local detector for photographs, generated images, video screenshots and short clips. It uses PyTorch for image features, NumPy for the decision models, FFmpeg for video decoding and Gradio for the interface.

**Source release.** You can explore the interface and run the software tests without the original data. Predictions require a matching set of locally trained model files. Training data, precomputed features, model weights and sample media are excluded.

## How it works

1. Select up to 16 textured regions at 64 × 64 pixels while preserving native detail.
2. Run two RGB CNNs and two CNNs that also receive a high-frequency residual computed with the discrete Fourier transform. Pool the crop scores, feature means and standard deviations into a 1,028-value description.
3. Choose a classifier for regular images or video frames. The screenshot path includes a video-trained adjustment and checks for unstable results under compression.
4. For a local clip, combine evidence from up to seven sampled frames with short bursts of adjacent frames. A separate model measures changes in texture and motion. Limited footage and strong frame evidence have dedicated fallback rules.

The research tools also include a small Vision Transformer trained with masked frequency modeling. See [research credits and rights](THIRD_PARTY.md).

## Run locally

Use Python 3.11. These examples use PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

On macOS or Linux use `.venv/bin/python` in place of the Windows interpreter path. The app defaults to [localhost on port 7860](http://127.0.0.1:7860/). A source-only checkout shows a preview notice and prevents predictions.

### Enable predictions with your own trained files

Restore a complete, trusted set of compatible files under the ignored `verified/` folder before starting the app. These names match the default training configuration.

| Directory | Local files |
| --- | --- |
| `verified/v2/` | `policy.json`, `cnn_42.pt`, `cnn_77.pt`, `spectral_42.pt`, `spectral_77.pt` |
| `verified/sources/` | `settings.json`, `photo.npz`, `video.npz` |
| `verified/youtube/` | `rule.json`, `adapter.npz` |
| `verified/sequence/` | `policy.json`, `classifier.npz` |

Keep the policies and learned parameters from the same run. The loader checks file fingerprints. The optional research comparisons require their own checkpoints. Only load model files you trust.

## Evaluation

The clip model used 122 training and 32 calibration videos. We compared the old frame-based method with the new clip model. Each clip contributes one prediction, including low-confidence calls.

| Group | AI detected, old → new | Real recognized, old → new |
| --- | --- | --- |
| Fresh 40 research clips | 4/20 → 12/20 | 19/20 → 19/20 |
| Earlier 40 research clips | 5/20 → 14/20 | 18/20 → 20/20 |
| Earlier clips re-encoded at 360p | 6/20 → 15/20 | 18/20 → 18/20 |
| Direct YouTube comparison | 2/4 → 3/4 | 4/4 → 4/4 |

The fresh group stayed separate until the model and threshold were fixed. Accuracy was **31/40 (77.5%)** with eight missed AI clips and one false alarm. Other rows informed development. Re-encoded clips repeat the original scenes. See the [aggregate results](docs/clip-evaluation.csv).

The research groups include MSVD camera footage and Sora and Veo 3 samples from ComGenVid. Compression, source age and subject matter may influence predictions. The direct YouTube comparison is very small. These results do not establish accuracy across YouTube. A verdict cannot authenticate a recording.

## Code map

| Area | Entry points |
| --- | --- |
| Interface and routing | [app.py](app.py), [media_ui.py](spai_mini/media_ui.py), [media_review.py](spai_mini/media_review.py) |
| CNN features | [media_model.py](spai_mini/media_model.py), [hybrid.py](spai_mini/hybrid.py), [fft_utils.py](spai_mini/fft_utils.py) |
| Image training | [train_verified.py](scripts/train_verified.py), [tune_sources.py](scripts/tune_sources.py) |
| Video training | [train_video_adapter.py](scripts/train_video_adapter.py), [video_motion.py](scripts/video_motion.py), [train_sequence.py](scripts/train_sequence.py) |
| Research comparison | [vit_tiny.py](spai_mini/vit_tiny.py), [mfm.py](spai_mini/mfm.py), [heads.py](spai_mini/heads.py) |

Training and analysis scripts expect separately acquired datasets, local split manifests and cached features. Older notebooks refer to historical local results. This repository does not include a one-command reproduction of the fitted models.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
```

Checks that depend on private data or saved weights skip when those inputs are absent. Passing unit tests verify software behavior. Predictive performance is measured separately on labeled data.
