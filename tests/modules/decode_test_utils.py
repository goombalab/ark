"""Shared accuracy checker for decode projections, normalization, and decay."""

import torch


def policy_check(actual, reference, counterpart):
    a,r,b=actual.double(),reference.double(),counterpart.double()
    assert torch.isfinite(a).all()
    assert (a-r).abs().max() <= 2*(b-r).abs().max()+1e-7
    assert (a-r).square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-30)<.005
