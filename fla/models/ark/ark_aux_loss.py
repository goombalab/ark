# -*- coding: utf-8 -*-
"""Ark auxiliary losses (router alignment + budget).

Numerical contract — epsilon-free alignment mixture (mix_vs_quadratic_KL)
-------------------------------------------------------------------------
The alignment loss KL(quad || mix) mixes the softmax and linear key
distributions with the router probabilities. It uses the same input contract
as Ark attention.

- Routing probabilities enter the alignment mixture LINEARLY (probability
  space): ``mix_k = m_k + log(p_s*A_k + p_l*L_k)`` with the per-key max
  shift ``m_k = max(la_k, ll_k)``, ``A_k = exp(la_k - m_k)``,
  ``L_k = exp(ll_k - m_k)``.  Their gradients are therefore the exact
  ONE-SIDED derivatives at the simplex boundary (p in {0, 1}):
  ``d mix_k / d p_l = L_k / (p_s*A_k + p_l*L_k) = exp(ll_k - mix_k)``,
  nonzero at ``p_l == 0`` when the contribution and ratio are representable.
  The model uses the logit-space mixture to avoid rounded score endpoints;
  finite precision still limits both score- and logit-space derivatives.
- ``p_l == 0`` exactly -> ``mix_k = log(p_s) + la_k`` exactly: the linear
  term is an exact algebraic zero (``0 * L_k``), never a fabricated
  ``e^-87`` floor.
- Branch log-probabilities are handled at full range via the per-key max
  shift; contributions below storage precision underflow to exact zero (the
  true limit), never to a fabricated floor.  The former -1e4 clamp is gone.
- Absent linear mass (``v == 0`` per key, or per row) contributes exactly
  zero probability and exactly zero gradient BY ALGEBRA (multiplied by an
  exact 0), not by clamp: ``v == 0`` keys get ``logits_lin = -inf``
  (``log_zero_absent``); rows whose linear branch carries no mass anywhere
  are excluded via a per-row has-lin mask and reduce to the pure-softmax
  mixture, so ``p_l`` receives zero gradient from them by algebra (the
  masked limit).
- Keys where both weighted terms vanish are excluded by a per-key has-mass
  mask. This is a finite-precision convention: exact KL is infinite if the
  target has positive mass but the mixture has none. Logit-space mixing
  avoids probability-endpoint rounding for finite router logits.
- Non-guarantees: per-element math is fp32 (fp64 only in test oracles);
  quantities below storage eps of their row scale are not reconstructed
  (blend-campaign rule).  In particular a key whose only surviving branch
  weight underflows in fp32 (e.g. ``p_s == 0`` with ``A_k`` below the
  smallest subnormal) is excluded rather than reconstructed.
- Active attention logits must be finite. Causally masked logits and absent
  linear mass use ``-inf``; the fused kernels handle empty linear reductions.

EXP and 1+ELU are a stricter positive-map case: their auxiliary
feature dot is evaluated from preactivations in log space, avoiding loss of
positive mass from materializing tiny features. FP32 log coordinates still
have finite range and resolution. No absent-mass floor is introduced.

"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import torch.nn as nn

from fla.ops.ark.auxiliary.alignment_budget import (
    materialized_feature_alignment_and_budget,
    log_feature_alignment_and_budget_from_preactivations,
)
from fla.ops.ark.auxiliary.positive_feature_log_dot import _FEATURE_CODES as _LOG_FEATURE_CODES


def compute_aux_budget_loss_from_frac(
    linear_frac: torch.Tensor,
    target_budget: Optional[float],
) -> torch.Tensor:
    """One-sided MSE budget loss over a pre-aggregated linear fraction."""
    if target_budget is None:
        target_budget = 1.0
    deficit = float(target_budget) - linear_frac
    return deficit.clamp_min(0.0).pow(2)


class LogFeatureAuxInput(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    q_preactivation: torch.Tensor
    k_preactivation: torch.Tensor
    log_decay: torch.Tensor
    router_logits: torch.Tensor
    sampled_queries: torch.Tensor


class AuxLoss(nn.Module):
    def __init__(
        self,
        num_aux_queries: int = 10,
        router_threshold: float = 0.5,
        feature_map: Optional[str] = None,
        detach_inputs_for_aux_loss: bool = True,
    ) -> None:
        super().__init__()
        self.num_aux_queries = num_aux_queries
        self.router_threshold = router_threshold
        self.feature_map = feature_map
        self.detach_inputs_for_aux_loss = bool(detach_inputs_for_aux_loss)

    def _use_feature_preactivations(
        self,
        q_feature: Optional[torch.Tensor],
        k_feature: Optional[torch.Tensor],
        q_feature_preactivation: Optional[torch.Tensor],
        k_feature_preactivation: Optional[torch.Tensor],
    ) -> bool:
        use_preactivations = q_feature_preactivation is not None
        assert use_preactivations == (k_feature_preactivation is not None), (
            "log-feature q/k preactivations must be provided together"
        )
        has_features = q_feature is not None
        assert has_features == (k_feature is not None), (
            "materialized q/k features must be provided together"
        )
        assert has_features != use_preactivations, (
            "provide either materialized q/k features or q/k feature preactivations"
        )
        assert self.feature_map not in _LOG_FEATURE_CODES or use_preactivations, (
            f"{self.feature_map} auxiliary alignment requires log-feature q/k preactivations"
        )
        if use_preactivations:
            assert (self.feature_map or "exp") in _LOG_FEATURE_CODES, (
                f"log-feature auxiliary preactivations do not support {self.feature_map!r}"
            )
        return use_preactivations

    def compute_alignment_fused(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        q_feature: Optional[torch.Tensor],
        k_feature: Optional[torch.Tensor],
        logf_cumsum: torch.Tensor,
        router_logits: torch.Tensor,
        linear_scale: float,
        q_feature_preactivation: Optional[torch.Tensor] = None,
        k_feature_preactivation: Optional[torch.Tensor] = None,
        idx_override: Optional[torch.Tensor] = None,
        return_token_count: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        B, T = q.shape[:2]
        use_preactivations = self._use_feature_preactivations(
            q_feature,
            k_feature,
            q_feature_preactivation,
            k_feature_preactivation,
        )
        assert q.is_cuda, "fused Ark auxiliary loss requires CUDA"
        if idx_override is None:
            idx_override = torch.randint(
                0,
                T,
                (B, self.num_aux_queries),
                device=q.device,
            )

        common = {
            "q": q,
            "k": k,
            "logf_cumsum": logf_cumsum,
            "router_logits": router_logits,
            "idx": idx_override,
            "linear_scale": float(linear_scale),
            "router_threshold": float(self.router_threshold),
            "return_token_count": return_token_count,
        }

        # EXP/1+ELU consume preactivations; ReLU consumes materialized features.
        if use_preactivations:
            assert q_feature_preactivation is not None
            assert k_feature_preactivation is not None
            return log_feature_alignment_and_budget_from_preactivations(
                q_lin_preactivation=q_feature_preactivation,
                k_lin_preactivation=k_feature_preactivation,
                feature_map=self.feature_map or "exp",
                **common,
            )
        assert q_feature is not None and k_feature is not None
        return materialized_feature_alignment_and_budget(
            q_lin=q_feature,
            k_lin=k_feature,
            **common,
        )

    def forward_log_feature_batch(self, inputs, *, linear_scale):
        """Compute independent layer losses in one batched auxiliary operator."""
        batch = inputs[0].q.shape[0]
        q, k, q_pre, k_pre, decay, logits, indices = (
            torch.cat(parts, dim=0) for parts in zip(*inputs)
        )
        alignment, linear, count = self.compute_alignment_fused(
            q=q, k=k, q_feature=None, k_feature=None,
            q_feature_preactivation=q_pre, k_feature_preactivation=k_pre,
            logf_cumsum=decay, router_logits=logits, idx_override=indices,
            linear_scale=linear_scale, return_token_count=True,
        )
        return alignment, linear.reshape(len(inputs), batch).sum(0), count.reshape(len(inputs), batch).sum(0)

    def forward(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        q_feature: Optional[torch.Tensor],
        k_feature: Optional[torch.Tensor],
        logf_cumsum: torch.Tensor,
        router_logits: torch.Tensor,
        linear_scale: float,
        q_feature_preactivation: Optional[torch.Tensor] = None,
        k_feature_preactivation: Optional[torch.Tensor] = None,
        idx_override: Optional[torch.Tensor] = None,
        aux_loss_state: AuxLossForward | None = None,
    ) -> dict[str, torch.Tensor] | None:
        if self.detach_inputs_for_aux_loss:
            # Preserve the exact forward values and dtypes while cutting every
            # non-router auxiliary path. EXP/1+ELU use preactivations; ReLU
            # uses materialized features, so both representations must be
            # handled. Router logits intentionally remain attached.
            q = q.detach()
            k = k.detach()
            logf_cumsum = logf_cumsum.detach()
            q_feature = None if q_feature is None else q_feature.detach()
            k_feature = None if k_feature is None else k_feature.detach()
            q_feature_preactivation = (
                None
                if q_feature_preactivation is None
                else q_feature_preactivation.detach()
            )
            k_feature_preactivation = (
                None
                if k_feature_preactivation is None
                else k_feature_preactivation.detach()
            )
        if aux_loss_state is not None:
            aux_loss_state.defer(LogFeatureAuxInput(
                q, k, q_feature_preactivation, k_feature_preactivation,
                logf_cumsum, router_logits, idx_override,
            ))
            return None
        alignment_loss, linear_sum, token_count = self.compute_alignment_fused(
            q=q,
            k=k,
            q_feature=q_feature,
            k_feature=k_feature,
            logf_cumsum=logf_cumsum,
            router_logits=router_logits,
            linear_scale=linear_scale,
            q_feature_preactivation=q_feature_preactivation,
            k_feature_preactivation=k_feature_preactivation,
            idx_override=idx_override,
            return_token_count=True,
        )

        return {
            "alignment": alignment_loss,
            "linear_sum": linear_sum,
            "token_count": token_count,
        }


_DEFAULT_AUX_ALIGNMENT = AuxLoss.compute_alignment_fused
_DEFAULT_AUX_FORWARD = AuxLoss.forward


@torch.library.custom_op("ark::snapshot_budget_coefficient", mutates_args=())
def _snapshot_budget_coefficient(value: torch.Tensor) -> torch.Tensor:
    # The model updates the source buffer later in forward. Keep this snapshot
    # opaque so AOTAutograd cannot rematerialize it from the updated buffer.
    return value.clone()


@_snapshot_budget_coefficient.register_fake
def _snapshot_budget_coefficient_fake(value):
    return torch.empty_like(value)


def aggregate_aux_losses(model, layer_outputs, *, flush_and_update_lambda=True):
    """Reduce per-layer losses while keeping routing counts separate by example."""
    if not layer_outputs:
        return None

    alignment_term = torch.stack([output.alignment for output in layer_outputs]).sum() / len(model.layers)
    linear_sum = torch.stack([output.linear_sum for output in layer_outputs]).sum(dim=0)
    token_count = torch.stack([output.token_count for output in layer_outputs]).sum(dim=0)
    return _finish_aux_losses(
        model, alignment_term, linear_sum, token_count,
        flush_and_update_lambda=flush_and_update_lambda,
    )


def _finish_aux_losses(model, alignment_term, linear_sum, token_count, *, flush_and_update_lambda):
    """Combine alignment and the mean per-example routing penalty."""
    linear_frac = linear_sum / token_count.clamp_min(1.0)
    # Keep the coefficient used by this microbatch even if the buffer updates.
    budget_value = model.budget_lambda.to(linear_frac.dtype)
    budget_coefficient = (
        _snapshot_budget_coefficient(budget_value)
        if torch.compiler.is_compiling() else budget_value.clone()
    )
    budget_term = compute_aux_budget_loss_from_frac(linear_frac, model.config.target_budget).mean()
    raw_aux_loss = model.config.alignment_weight * alignment_term + budget_coefficient * budget_term
    model._record_aux_budget(linear_frac, budget_term, flush_and_update_lambda=flush_and_update_lambda)
    return raw_aux_loss


class AuxLossForward:
    """Own the auxiliary-loss inputs and aggregation for one model forward."""

    def __init__(self, model, hidden_states, *, attention_mask, use_cache, output_attentions):
        from fla.layers.ark import Ark

        self._model = model
        self._layer_outputs = []
        self._deferred_inputs: list[LogFeatureAuxInput] | None = None
        self.sampled_queries = None
        if model.training and attention_mask is None:
            self.sampled_queries = torch.randint(
                0, hidden_states.shape[1],
                (len(model.layers), hidden_states.shape[0], model.config.num_aux_queries),
                device=hidden_states.device,
            )

        if (self.sampled_queries is not None and not use_cache and not model.gradient_checkpointing
                and not output_attentions and not torch.compiler.is_compiling()
                and model.config.feature_map in _LOG_FEATURE_CODES
                and model.config.detach_inputs_for_aux_loss and len(model.layers) >= 8
                and hidden_states.shape[0] * hidden_states.shape[1] * len(model.layers) <= 131072
                and AuxLoss.compute_alignment_fused is _DEFAULT_AUX_ALIGNMENT
                and AuxLoss.forward is _DEFAULT_AUX_FORWARD
                and all(
                    type(layer.attn) is Ark and type(layer.attn.aux_loss) is AuxLoss
                    and layer.attn.aux_loss.feature_map == model.config.feature_map
                    and layer.attn.aux_loss.router_threshold == model.config.router_threshold
                    and layer.attn.aux_loss.detach_inputs_for_aux_loss
                    and layer.attn.linear_scale == model.layers[0].attn.linear_scale
                    and not layer.attn.aux_loss._forward_hooks and not layer.attn.aux_loss._forward_pre_hooks
                    and not layer._forward_hooks and not layer._forward_pre_hooks
                    and not layer.attn._forward_hooks and not layer.attn._forward_pre_hooks
                    for layer in model.layers
                )):
            self._deferred_inputs = []

    @property
    def layer_kwargs(self):
        return {} if self._deferred_inputs is None else {"aux_loss_state": self}

    def defer(self, inputs: LogFeatureAuxInput):
        self._deferred_inputs.append(inputs)

    def record(self, layer_output):
        if layer_output.alignment is not None:
            self._layer_outputs.append(layer_output)

    def finish(self, *, flush_and_update_lambda):
        if self._deferred_inputs is None:
            return aggregate_aux_losses(
                self._model, self._layer_outputs, flush_and_update_lambda=flush_and_update_lambda,
            )

        first = self._model.layers[0].attn
        totals = first.aux_loss.forward_log_feature_batch(
            self._deferred_inputs, linear_scale=first.linear_scale,
        )
        self._deferred_inputs.clear()
        return _finish_aux_losses(
            self._model, *totals, flush_and_update_lambda=flush_and_update_lambda,
        )
