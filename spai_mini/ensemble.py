"""Load the locked model mixture. Each member pools its own crop logits first."""
from pathlib import Path
import hashlib
import json
import torch
from spai_mini.hybrid import SpectralCNN
from spai_mini.utils import load_checkpoint


class ImageEnsemble(torch.nn.Module):
    def __init__(self, folder: Path, device):
        super().__init__()
        self.policy = json.loads((folder/"policy.json").read_text())
        self.names = self.policy["models"]
        self.members = torch.nn.ModuleList()
        weights = self.policy["weights"]
        if len(weights) != len(self.names) or min(weights)<0 or abs(sum(weights)-1)>1e-6:
            raise ValueError("Invalid model weights")
        self.register_buffer("mix",torch.tensor(weights,dtype=torch.float32,device=device))
        for name in self.names:
            path=folder/name
            if hashlib.sha256(path.read_bytes()).hexdigest()!=self.policy["fingerprints"][name]:
                raise ValueError(f"Model file changed since calibration: {name}")
            net=SpectralCNN(name.startswith("spectral_")).to(device,memory_format=torch.channels_last)
            load_checkpoint(path,net,map_location=device)
            self.members.append(net)
        self.eval()

    def image_scores(self, crops):
        from spai_mini.inference import aggregate_logits_batch
        logits=torch.stack([net(crops).float() for net in self.members])
        pooled=aggregate_logits_batch(logits,self.policy["agg"])
        return (self.mix*pooled).sum(), (self.mix[:,None]*logits).sum(0), pooled
