"""Staged decoupled loss functions for CoastWM four-stage curriculum training."""

import torch
from torch.nn import functional as F


def masked_mean(value, mask):
    weight = mask.to(value.dtype).expand_as(value)
    denom = weight.sum()
    return (value * weight).sum() / denom.clamp_min(1.0), bool(denom.item() > 0)


def giou(a, b):
    alo = a[..., :2] - a[..., 2:] / 2
    ahi = alo + a[..., 2:]
    blo = b[..., :2] - b[..., 2:] / 2
    bhi = blo + b[..., 2:]
    inter = (torch.minimum(ahi, bhi) - torch.maximum(alo, blo)).clamp_min(0).prod(-1)
    union = a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - inter
    enc = (torch.maximum(ahi, bhi) - torch.minimum(alo, blo)).clamp_min(0).prod(-1)
    return inter / union.clamp_min(1e-12) - (enc - union) / enc.clamp_min(1e-12)


def state_cxcywh(state):
    return torch.cat([state[..., :2], state[..., 2:].clamp(-12, 4).exp()], -1)


def geometry_terms(output, labels, variant, norm):
    terms = {}
    if variant != 'direct' and 'flow' in output:
        f_err = F.smooth_l1_loss(
            output['flow'] / norm['spatial_flow_scale'],
            labels['flow'] / norm['spatial_flow_scale'],
            reduction='none',
        )
        terms['flow'], _ = masked_mean(f_err, labels['flow_valid'][:, :, None])
        p_err = F.smooth_l1_loss(
            output['pointmap'] / norm['point_scale'],
            labels['pointmap'] / norm['point_scale'],
            reduction='none',
        )
        terms['pointmap'], _ = masked_mean(p_err, labels['pointmap_valid'][:, :, None])
    return terms


def future_terms(output, labels):
    """Separate target-region and background latent MSE to avoid background dominance."""
    sq = (output['future'] - labels['future']).square()
    fvalid = labels['future_valid']
    tmask = fvalid & labels['target_mask']
    bmask = fvalid & (~labels['target_mask'])
    tgt_mse, has_t = masked_mean(sq, tmask[:, :, None])
    bg_mse, has_b = masked_mean(sq, bmask[:, :, None])
    all_mse, _ = masked_mean(sq, fvalid[:, :, None])
    if not has_t:
        tgt_mse = all_mse
    if not has_b:
        bg_mse = all_mse
    return dict(future_target=tgt_mse, future_bg=bg_mse, future_all=all_mse)


def spatial_aux_terms(output, labels, config):
    """Auxiliary localization supervision through the frozen LightFC-X head."""
    b, h = output['score_map'].shape[:2]
    index = labels['cell_index'].reshape(b * h)

    def gather(field):
        return field.reshape(b * h, 2, 256).gather(2, index[:, None, None].expand(-1, 2, 1)).squeeze(-1).reshape(b, h, 2)

    offset, size = gather(output['offset_map']), gather(output['size_map'])
    xy = torch.stack([labels['cell_index'] % 16, labels['cell_index'] // 16], -1).to(offset.dtype)
    crop = torch.cat([(xy + offset) / 16, size], -1)
    valid = labels['localization_valid']
    box_l1, _ = masked_mean((crop - labels['crop_target']).abs(), valid[..., None])
    box_giou, _ = masked_mean(1 - giou(crop, labels['crop_target']), valid)
    p = output['score_map'].clamp(1e-6, 1 - 1e-6)
    target = labels['heatmap']
    alpha, beta = config['focal_alpha'], config['focal_beta']
    pos = target.eq(1).to(p.dtype)
    neg = target.lt(1).to(p.dtype)
    err = -(torch.log(p) * (1 - p).pow(alpha) * pos + torch.log(1 - p) * p.pow(alpha) * (1 - target).pow(beta) * neg)
    support = labels['head_support'][:, :, None] & valid[..., None, None, None]
    heat_focal, _ = masked_mean(err, support)
    return dict(spatial_box_l1=box_l1, spatial_box_giou=box_giou, spatial_heatmap=heat_focal)


def readout_terms(output, inputs, labels):
    """Box state readout losses: size-normalized L1, GIoU, step-motion consistency, and attention KL."""
    pred = output['means']
    truth = labels['target']
    valid = labels['valid']
    wh = inputs['origin'][:, None, 2:].clamp(-12, 4).exp().clamp_min(1e-3)
    center_err = F.smooth_l1_loss(
        (pred[..., :2] - truth[..., :2]) / wh,
        torch.zeros_like(pred[..., :2]),
        beta=0.25,
        reduction='none',
    )
    size_err = F.smooth_l1_loss(
        pred[..., 2:] - truth[..., 2:],
        torch.zeros_like(pred[..., 2:]),
        beta=0.25,
        reduction='none',
    )
    state_l1, _ = masked_mean(torch.cat([center_err, size_err], -1), valid[..., None])
    state_giou, _ = masked_mean(1 - giou(state_cxcywh(pred), state_cxcywh(truth)), valid)

    prev_pred = torch.cat([inputs['origin'][:, None], pred[:, :-1]], 1)
    prev_truth = torch.cat([inputs['origin'][:, None], truth[:, :-1]], 1)
    prev_valid = torch.cat([torch.ones_like(valid[:, :1]), valid[:, :-1]], 1) & valid
    step_pred = (pred[..., :2] - prev_pred[..., :2]) / wh
    step_truth = (truth[..., :2] - prev_truth[..., :2]) / wh
    step_motion, _ = masked_mean(
        F.smooth_l1_loss(step_pred, step_truth, beta=0.1, reduction='none'),
        prev_valid[..., None],
    )

    hvalid = labels['heat_valid'] & output['readout_valid'].flatten(2).any(-1)
    log_p = F.log_softmax(output['logits'].flatten(2), -1)
    target_prob = labels['heat'].flatten(2)
    kl_map = -(target_prob * log_p).sum(-1)
    attn_kl, has_h = masked_mean(kl_map, hvalid)
    if not has_h:
        attn_kl = pred.sum() * 0.0
    return dict(state_l1=state_l1, state_giou=state_giou, step_motion=step_motion, attn_kl=attn_kl)


def stage_loss(stage, output, inputs, labels, variant, norm, config):
    """Select and weight active loss terms for each curriculum stage."""
    w = config['loss_weights']
    terms = {}
    if stage == 'geom':
        terms.update(geometry_terms(output, labels, variant, norm))
        active = ['flow', 'pointmap']
    elif stage == 'future':
        terms.update(geometry_terms(output, labels, variant, norm))
        terms.update(future_terms(output, labels))
        if 'score_map' in output:
            terms.update(spatial_aux_terms(output, labels, config))
        active = [
            'future_target', 'future_bg', 'flow', 'pointmap',
            'spatial_box_l1', 'spatial_box_giou', 'spatial_heatmap',
        ]
    elif stage == 'readout':
        terms.update(readout_terms(output, inputs, labels))
        active = ['state_l1', 'state_giou', 'step_motion', 'attn_kl']
    elif stage == 'joint':
        terms.update(geometry_terms(output, labels, variant, norm))
        terms.update(future_terms(output, labels))
        terms.update(readout_terms(output, inputs, labels))
        if 'score_map' in output:
            terms.update(spatial_aux_terms(output, labels, config))
        active = list(terms.keys())
    else:
        raise RuntimeError('Unknown training stage: ' + str(stage))

    used = {k: terms[k] for k in active if k in terms and w.get(k, 0.0) > 0}
    total = sum(w[k] * v for k, v in used.items()) if used else output['means'].sum() * 0.0
    return total, terms
