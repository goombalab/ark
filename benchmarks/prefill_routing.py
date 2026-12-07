"""Controlled-retention fixtures prepared entirely outside GPU timing."""

import torch


class StaticPrefillRouting:
    """Controlled-retention prefill fixture: zero GPU work during replay.

    Controlled logits are constructed before capture. The genuine projection and
    routing kernels still run; a module hook supplies the prepared logits. This
    models controlled retention, not learned routing quality. Prefill only.
    """

    def __init__(self, model, batch, prompt_length, seed, *, capacity=None):
        self.entries = []
        if model.config.model_type != "ark":
            return
        t = prompt_length
        length = prompt_length if capacity is None else capacity
        if length < t:
            raise ValueError("routing capacity must cover the prompt")
        for i, layer in enumerate(model.model.layers):
            attn = layer.attn
            gen = torch.Generator(device="cuda").manual_seed(seed + 1009 * i)
            scores = (
                torch.rand(
                    (length, batch, attn.num_kv_heads),
                    device="cuda",
                    generator=gen,
                    dtype=torch.float32,
                )[:t]
                .permute(1, 0, 2)
                .contiguous()
            )
            mask = scores > attn.router_threshold
            logits = torch.where(mask, torch.inf, -torch.inf).to(attn.input_proj.storage_dtype)

            def project(module, inputs, outputs, logits=logits):
                router_logits = outputs["router_proj"]
                if router_logits.shape[:2] != logits.shape[:2]:
                    # Routing is shared with decode now; this fixture controls
                    # only the prompt. Subsequent single tokens route normally.
                    if router_logits.shape[1] == 1 and router_logits.shape[0] == logits.shape[0]:
                        return outputs
                    raise ValueError("static prefill fixture shape mismatch")
                return {**outputs, "router_proj": logits}

            self.entries.append(attn.input_proj.register_forward_hook(project))

    def close(self):
        for handle in self.entries:
            handle.remove()
        self.entries = []
