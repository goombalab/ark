"""Independent FP64 raw recurrence and attention oracle; no production kernels."""
import torch


def raw_decode_reference(**inputs):
    q, k, v = (inputs[name].double()[:, 0] for name in ('q_lin', 'k_lin', 'v_lin'))
    b, hq, d = q.shape
    h = k.shape[1]
    state = inputs.get('initial_state')
    if state is None:
        num = torch.zeros(b, h, d, v.shape[-1], device=q.device, dtype=torch.float64)
        den = torch.zeros(b, h, d, device=q.device, dtype=torch.float64)
    else:
        num, den = (x.double() for x in state)
    g = inputs.get('logf_lin')
    decay = torch.ones(b, h, device=q.device) if g is None else g[:, 0, ::g.shape[-1] // h].double().exp()
    route = inputs.get('linear_route')
    if route is not None:
        k = k * route.reshape(b, h, 1)
    num = decay[..., None, None] * num + k[..., None] * v[..., None, :]
    den = decay[..., None] * den + k
    lin_num = torch.einsum('bhk,bhkv->bhv', q * inputs['linear_scale'], num.repeat_interleave(hq // h, 1))
    lin_den = (q * inputs['linear_scale'] * den.repeat_interleave(hq // h, 1)).sum(-1)
    output = torch.zeros_like(lin_num)
    keys, values = inputs['k_buf'].double(), inputs['v_buf'].double()
    hk, capacity = keys.shape[2], keys.shape[1]
    positions = inputs['q_pos_start'].reshape(b, -1)
    timeline = inputs['logf_cumsum'].double()
    counts = inputs.get('n_valid')
    for batch in range(b):
        for head in range(hq):
            kv_head = head // (hq // hk)
            pos = int(positions[batch, head // (hq // positions.shape[1])])
            idx = inputs['key_idx'][batch, :, kv_head]
            valid = (idx >= 0) & (idx <= pos)
            if counts is not None:
                valid &= torch.arange(capacity, device=q.device) < counts[batch, kv_head]
            logits = (keys[batch, valid, kv_head] @ inputs['q'][batch, 0, head].double()) * inputs['attention_scale']
            logits += timeline[batch, pos, head // (hq // timeline.shape[-1])]
            logits -= inputs['logk_buf'][batch, valid, kv_head].double()
            # Include the raw branch as one extra weighted observation.
            mass = lin_den[batch, head]
            log_mass = mass.log() if mass > 0 else torch.full_like(mass, -torch.inf)
            all_logits = torch.cat((logits, log_mass[None]))
            if torch.isneginf(all_logits).all():
                continue
            mean = lin_num[batch, head] / mass if mass > 0 else torch.zeros_like(lin_num[batch, head])
            all_values = torch.cat((values[batch, valid, kv_head], mean[None]))
            output[batch, head] = (all_logits.softmax(0)[:, None] * all_values).sum(0)
    return output[:, None], (num, den)
