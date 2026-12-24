"""Decode distinct local response peaks from frozen real head maps, without Torch."""
import cv2
import numpy as np


def require(value, message):
    if not value:
        raise ValueError(message)


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    overlap = np.maximum(0, np.minimum(a[:2]+a[2:], b[:2]+b[2:]) - np.maximum(a[:2], b[:2]))
    inter = float(np.prod(overlap))
    return inter / (float(np.prod(a[2:]) + np.prod(b[2:])) - inter)


def extract(arrays, crop, maximum=5):
    require(1 <= maximum <= 5, 'At most five distinct candidates')
    for name, shape in [('score_map', (1, 1, 16, 16)), ('response_hann', (1, 1, 16, 16)),
                        ('size_map', (1, 2, 16, 16)), ('offset_map', (1, 2, 16, 16))]:
        require(arrays[name].shape == shape and arrays[name].dtype == np.float32
                and np.isfinite(arrays[name]).all(), 'Invalid cached map: ' + name)
    score, response = arrays['score_map'][0, 0], arrays['response_hann'][0, 0]
    sizes, offsets = arrays['size_map'][0], arrays['offset_map'][0]
    require(crop['box_readout'] == 'upstream_continuous', 'Explicit original readout required')
    require(crop['output_size'] == 256 and crop['side'] > 0, 'Unexpected search geometry')
    padded = arrays['padding_mask']
    require(padded.shape == (256, 256) and padded.dtype == np.bool_, 'Invalid padding mask')
    peaks = (response == cv2.dilate(response, np.ones((3, 3), np.uint8))) & (response > 0)
    ids = sorted(np.flatnonzero(peaks).tolist(), key=lambda index: (-float(response.flat[index]), index))
    candidates = []
    # Official decoder: (cell+offset)/16, with no additional half-cell shift.
    origin = np.asarray(crop['legacy_origin_xy'], dtype=float)
    for index in ids:
        y, x = divmod(index, 16)
        norm = np.array([(np.float32(x)+offsets[0, y, x])/np.float32(16),
                         (np.float32(y)+offsets[1, y, x])/np.float32(16),
                         sizes[0, y, x], sizes[1, y, x]], dtype=np.float32)
        center_crop = norm[:2] * np.float32(256)
        u, v = np.floor(center_crop).astype(int)
        if norm[2] <= 0 or norm[3] <= 0 or not (0 <= u < 256 and 0 <= v < 256) or padded[v, u]:
            continue
        pixel = norm * np.float32(crop['output_size']) / np.float32(crop['resize_factor'])
        box = np.concatenate([origin + pixel[:2] - pixel[2:]/2, pixel[2:]]).tolist()
        if any(iou(box, prior['box_unclipped_rgb_xywh']) > .7
               or max(abs(x-prior['cell_xy'][0]), abs(y-prior['cell_xy'][1])) <= 1
               for prior in candidates):
            continue
        candidates.append({'rank': len(candidates), 'cell_xy': [x, y],
            'crop_normalized_cxcywh': norm.tolist(), 'box_unclipped_rgb_xywh': box,
            'raw_response': float(score[y, x]), 'hann_response': float(response[y, x]),
            'identity_label': None, 'identity_probability': None, 'observation_covariance': None})
        if len(candidates) == maximum:
            break
    return candidates
