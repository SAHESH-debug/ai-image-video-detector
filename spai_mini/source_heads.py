"""Shared inference for the separately trained photo and video networks."""
import numpy as np


def predict(features, params):
    x = np.asarray(features, dtype=np.float32)
    if x.shape[-1] != len(params["center"]):
        raise ValueError("Incompatible feature extractor")
    z = np.clip((x - params["center"]) / params["scale"], -5., 5.)
    predictions = []
    for w, b, v, c in zip(params["hidden"], params["bias"], params["out"], params["offset"]):
        hidden = np.maximum(z @ w + b, 0.)
        predictions.append(hidden @ v + c)
    return np.mean(predictions, axis=0, dtype=np.float64)
