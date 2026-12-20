# Research credits and rights

## Spectral learning

The mini-SPAI experiments draw on Dimitrios Karageorgiou, Symeon Papadopoulos, Ioannis Kompatsiaris and Efstratios Gavves, [Any-Resolution AI-Generated Image Detection by Spectral Learning](https://arxiv.org/abs/2411.19417), CVPR 2025.

The [official SPAI repository](https://github.com/mever-team/spai) identifies its code and weights as Apache 2.0. A [copy of the upstream license](docs/Apache-2.0-SPAI.txt) is included for reference. The official repository and its checkpoints are separate downloads. The comparison script expects an independently supplied copy.

This independent implementation uses fixed-size crops and small encoders. It adds RGB and Fourier-residual CNNs, source-specific classifiers and a clip-level motion model. It is unaffiliated with the original authors.

## Data and dependencies

Dataset rights vary by source. Examples used in experiments include [FFHQ](https://github.com/NVlabs/ffhq-dataset#licenses), [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images), [GenImage](https://github.com/GenImage-Dataset/GenImage), [MSVD](https://vsubhashini.github.io/s2vt.html) and [ComGenVid](https://huggingface.co/datasets/OmerXYZ/comgenvid). FFHQ specifies noncommercial and attribution conditions and documents separate licenses for individual photos.

The repository excludes the media, dataset manifests, generated crops, feature caches and trained parameters. Obtain permission and review each source's terms before collecting, using or redistributing data or trained artifacts. The presence of download code grants no rights to external content.

Third-party packages listed in [requirements.txt](requirements.txt) are installed separately and retain their respective licenses. No dependency binaries are bundled.

## Original contributions

No general open-source license has been selected for original contributions to this repository. The upstream Apache license applies only to material covered by that license. Rights granted by third-party licenses remain in effect.
