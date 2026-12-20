"""A video-trained correction on top of the frozen frame model."""
import numpy as np


def video_signal(x, params):
    z = np.clip((x - params["center"]) / params["scale"], -5., 5.)
    return z @ params["beta"]


def combined_score(x, previous_margin, params, setting):
    old = np.tanh(previous_margin / setting["old_scale"])
    new = video_signal(x,params)
    return (1. - setting["mix"]) * old + setting["mix"] * np.clip(new,-1.5,1.5)


def screenshot_verdict(previous, current, weak):
    """Use the original classifier as tie-breaker for unstable, weak changes."""
    native=current[...,0]
    divided=(current.min(axis=-1)<0) & (current.max(axis=-1)>=0)
    fallback=(np.abs(native)<=weak) & divided & ((previous>=0)!=(native>=0))
    return np.where(fallback,previous,native),fallback
