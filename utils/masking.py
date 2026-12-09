"""Reconstruction over valid sequence positions only."""


def masked_mse(prediction, target, valid):
    error = (prediction - target.detach()).square().mean(dim=-1)
    weight = valid.to(error)
    return (error * weight).sum() / weight.sum().clamp_min(1)
