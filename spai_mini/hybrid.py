"""Compare the CNN baseline to an RGB + hand-coded Fourier residual model."""
import torch
from torch import nn
from spai_mini.baselines import SimpleCNN
from spai_mini.fft_utils import fft2c, ifft2c, radial_distance


class SpectralCNN(nn.Module):
    """Feed independent RGB and high-frequency detail channels to the existing CNN."""

    def __init__(self, spectral=True):
        super().__init__()
        self.spectral = spectral
        self.cnn = SimpleCNN(in_channels=6 if spectral else 3)
        if spectral:
            radius = radial_distance(64,64)
            # Smooth transition limits ringing around edges.
            self.register_buffer("mask", 1.0-torch.exp(-0.5*(radius/12.)**2))

    def forward(self,x):
        if self.spectral:
            detail = ifft2c(fft2c(x)*self.mask).real
            x = torch.cat((x, (detail*6).clamp(-1,1)),dim=1)
        return self.cnn(x.contiguous(memory_format=torch.channels_last))
