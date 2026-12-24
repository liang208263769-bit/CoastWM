"""Side-by-side RGB-T tracking visualization utility.

Color legend:
- Yellow: committed tracker output (committed_box_rgb_xywh)
- Green: observer candidate boxes
- Blue: ground truth (optional)
- Frame 0 is labeled as Initialization.
"""

from pathlib import Path

import cv2
import numpy as np

COLOR_COMMITTED = (0, 220, 255)   # BGR yellow
COLOR_CANDIDATE = (60, 210, 60)   # BGR green
COLOR_GT = (255, 130, 30)         # BGR blue
COLOR_INIT = (0, 220, 255)


def _draw_box(img: np.ndarray, box_xywh, color, thickness: int = 2, label: str = None):
    x, y, w, h = [int(round(float(v))) for v in box_xywh]
    cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness, lineType=cv2.LINE_AA)
    if label:
        cv2.putText(
            img,
            label,
            (x, max(16, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


def render_tracking_video(
    seq,
    committed_boxes_rgb_xywh: list,
    branches: list,
    out_video_path,
    candidates_per_frame: list = None,
    gt_boxes: list = None,
    fps: float = 20.0,
    side_by_side_ir: bool = True,
):
    """Render committed RGB-T tracking outputs into an MP4 video."""
    out_path = Path(out_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = min(len(seq), len(committed_boxes_rgb_xywh))
    h, w = seq.hw
    canvas_w = w * 2 if side_by_side_ir else w
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (canvas_w, h))

    try:
        for t in range(n):
            _, img6 = seq.frame(t)
            rgb_bgr = cv2.cvtColor(img6[:, :, :3], cv2.COLOR_RGB2BGR)
            ir_bgr = cv2.cvtColor(img6[:, :, 3:6], cv2.COLOR_RGB2BGR)

            if gt_boxes is not None and t < len(gt_boxes):
                gb = gt_boxes[t]
                if gb is not None and gb[2] > 0 and gb[3] > 0:
                    _draw_box(rgb_bgr, gb, COLOR_GT, thickness=2, label='GT')
                    if side_by_side_ir:
                        _draw_box(ir_bgr, gb, COLOR_GT, thickness=2, label='GT')

            if candidates_per_frame is not None and t < len(candidates_per_frame):
                for cand in candidates_per_frame[t]:
                    _draw_box(rgb_bgr, cand['box_rgb_xywh'], COLOR_CANDIDATE, thickness=1)

            cbox = committed_boxes_rgb_xywh[t]
            br = branches[t] if t < len(branches) else ''
            box_tag = 'Init' if t == 0 else f'CoastWM [{br}]'
            _draw_box(rgb_bgr, cbox, COLOR_INIT if t == 0 else COLOR_COMMITTED, thickness=2, label=box_tag)
            if side_by_side_ir:
                _draw_box(ir_bgr, cbox, COLOR_INIT if t == 0 else COLOR_COMMITTED, thickness=2)

            canvas = np.concatenate([rgb_bgr, ir_bgr], axis=1) if side_by_side_ir else rgb_bgr

            overlay = canvas.copy()
            cv2.rectangle(overlay, (0, 0), (canvas_w, 34), (20, 20, 20), -1)
            canvas = cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0)

            status_txt = f'Frame {t:04d}/{n - 1:04d} | Mode: {"Initialization" if t == 0 else br}'
            cv2.putText(canvas, status_txt, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)

            lx = max(360, canvas_w - 430)
            cv2.rectangle(canvas, (lx, 11), (lx + 14, 23), COLOR_COMMITTED, -1)
            cv2.putText(canvas, 'Committed', (lx + 20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_COMMITTED, 1, cv2.LINE_AA)
            lx += 118
            if candidates_per_frame is not None:
                cv2.rectangle(canvas, (lx, 11), (lx + 14, 23), COLOR_CANDIDATE, -1)
                cv2.putText(canvas, 'Candidates', (lx + 20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_CANDIDATE, 1, cv2.LINE_AA)
                lx += 118
            if gt_boxes is not None:
                cv2.rectangle(canvas, (lx, 11), (lx + 14, 23), COLOR_GT, -1)
                cv2.putText(canvas, 'GT', (lx + 20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_GT, 1, cv2.LINE_AA)

            writer.write(canvas)
    finally:
        writer.release()

    return out_path
