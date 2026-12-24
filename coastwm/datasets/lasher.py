"""LasHeR benchmark sequence loader and standard OPE / outage evaluation utilities."""

from pathlib import Path
import re
import cv2
import numpy as np

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}
_NUM_RE = re.compile(r'(\d+)')


def _natural_key(path: Path):
    """Natural sort key for numeric frame filenames."""
    parts = _NUM_RE.split(path.name)
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _is_valid_seq_dir(d: Path) -> bool:
    """Check whether path is a valid LasHeR sequence directory."""
    if not d.is_dir():
        return False
    has_vis = (d / 'visible').is_dir()
    has_ir = (d / 'infrared').is_dir()
    has_gt = (d / 'visible.txt').is_file() or (d / 'init.txt').is_file()
    return has_vis and has_ir and has_gt


def load_sequence_list(candidates) -> list:
    """Read sequence names from testingsetList.txt if available."""
    for p_str in candidates:
        p = Path(p_str)
        if p.is_file():
            names = [line.strip() for line in p.read_text(encoding='utf-8', errors='ignore').splitlines() if line.strip()]
            if names:
                return names
    return []


def discover_lasher_root(search_roots, seq_list=None) -> Path:
    """Discover the root folder containing LasHeR sequence subdirectories."""
    probe_names = set(seq_list[:10]) if seq_list else {'10runone', '11leftboy', 'yellowskirt'}
    best_dir = None
    best_hits = 0

    cand_dirs = []
    for r_str in search_roots:
        r = Path(r_str)
        if not r.is_dir():
            continue
        cand_dirs.append(r)
        for sub in sorted(r.iterdir()):
            if sub.is_dir():
                cand_dirs.append(sub)
                for sub2 in sorted(sub.iterdir()):
                    if sub2.is_dir():
                        cand_dirs.append(sub2)

    seen = set()
    for d in cand_dirs:
        rp = str(d.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        # Prefer matching expected sequence names, otherwise count valid subdirectories
        hits = sum(1 for name in probe_names if _is_valid_seq_dir(d / name))
        if hits > best_hits:
            best_hits = hits
            best_dir = d
        else:
            valid_cnt = sum(1 for sub in d.iterdir() if _is_valid_seq_dir(sub))
            if valid_cnt >= 1 and valid_cnt > best_hits:
                best_dir = d
                best_hits = valid_cnt

    if best_dir is None:
        raise FileNotFoundError(
            f'No valid LasHeR TestingSet directory found in: {search_roots}'
        )
    return best_dir


def parse_gt_file(gt_path: Path) -> np.ndarray:
    """Parse LasHeR x,y,w,h ground-truth bounding boxes."""
    rows = []
    for raw in gt_path.read_text(encoding='utf-8', errors='ignore').splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [tok for tok in re.split(r'[,\s\t]+', line) if tok]
        if len(parts) < 4:
            continue
        vals = [float(parts[i]) for i in range(4)]
        rows.append(vals)
    if not rows:
        raise RuntimeError(f'Empty or malformed ground-truth file: {gt_path}')
    return np.asarray(rows, dtype=np.float64)


class LasHeRSequence:
    """Reader for a single unpacked LasHeR RGB-T sequence."""

    def __init__(self, seq_name: str, seq_dir: Path):
        self.name = seq_name
        self.seq_dir = Path(seq_dir)
        vis_dir = self.seq_dir / 'visible'
        ir_dir = self.seq_dir / 'infrared'
        self.rgb_paths = sorted(
            [p for p in vis_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
            key=_natural_key,
        )
        self.ir_paths = sorted(
            [p for p in ir_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
            key=_natural_key,
        )
        gt_path = self.seq_dir / 'visible.txt'
        if not gt_path.is_file():
            gt_path = self.seq_dir / 'init.txt'
        gt_all = parse_gt_file(gt_path)

        # Align RGB, IR, and GT counts across occasional 1-frame tail mismatches
        self.raw_counts = dict(rgb=len(self.rgb_paths), ir=len(self.ir_paths), gt=len(gt_all))
        n = min(len(self.rgb_paths), len(self.ir_paths), len(gt_all))
        if n < 2:
            raise RuntimeError(f'Insufficient frames in sequence {seq_name}: {self.raw_counts}')
        self.rgb_paths = self.rgb_paths[:n]
        self.ir_paths = self.ir_paths[:n]
        self.gt_boxes = gt_all[:n]

        # Read frame 0 to determine image resolution and validate initial box
        f0 = cv2.imread(str(self.rgb_paths[0]), cv2.IMREAD_COLOR)
        if f0 is None:
            raise RuntimeError(f'Failed to decode initial frame: {self.rgb_paths[0]}')
        self.hw = (int(f0.shape[0]), int(f0.shape[1]))
        self.initial_box = [float(v) for v in self.gt_boxes[0]]
        if self.initial_box[2] <= 0.0 or self.initial_box[3] <= 0.0:
            raise RuntimeError(f'Invalid initial box for {seq_name}: {self.initial_box}')

    def __len__(self) -> int:
        return len(self.rgb_paths)

    def frame(self, t: int):
        """Load frame t as (frame_id, 6-channel uint8 RGB+IR image)."""
        rgb = cv2.imread(str(self.rgb_paths[t]), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(self.ir_paths[t]), cv2.IMREAD_COLOR)
        if rgb is None or ir is None:
            raise RuntimeError(f'Failed to read frame t={t} in {self.name}')
        if ir.shape[:2] != rgb.shape[:2]:
            ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        img6 = np.concatenate(
            [cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)],
            axis=2,
        )
        return self.rgb_paths[t].stem, img6


def build_lasher_catalog(cfg: dict, root_override: str = None) -> tuple:
    """Build LasHeR sequence catalog returning (root_dir, [(seq_name, seq_dir), ...])."""
    seq_list = load_sequence_list(cfg.get('sequence_list_candidates', []))
    search_roots = [root_override] if root_override else cfg.get('dataset_search_roots', [])
    root_dir = discover_lasher_root(search_roots, seq_list=seq_list)

    if seq_list:
        missing = [s for s in seq_list if not _is_valid_seq_dir(root_dir / s)]
        if missing:
            raise FileNotFoundError(
                f'Missing {len(missing)} sequences under {root_dir} (examples: {missing[:5]})'
            )
        entries = [(s, root_dir / s) for s in seq_list]
    else:
        entries = sorted(
            [(d.name, d) for d in root_dir.iterdir() if _is_valid_seq_dir(d)],
            key=lambda x: x[0],
        )
    return root_dir, entries


def resolve_deg_range(bm_cfg: dict, n_frames: int):
    """Resolve [deg_lo, deg_hi] outage window given benchmark config and sequence length."""
    if bm_cfg.get('degradation_mode') is None:
        return None
    s0 = int(bm_cfg['start_frame'])
    dur = int(bm_cfg['duration_frames'])
    if n_frames >= s0 + dur + 5:
        return (s0, s0 + dur - 1)
    eff_s = max(5, min(s0, n_frames // 3))
    eff_e = min(eff_s + dur - 1, max(eff_s, n_frames - 3))
    return (eff_s, eff_e)


def evaluate_lasher_sequence(
    pred_boxes,
    gt_boxes,
    deg_range=None,
    branches=None,
    pr_thresh_px: float = 20.0,
    npr_thresh: float = 0.20,
) -> dict:
    """Evaluate a single LasHeR sequence with OPE metrics and optional outage-window stats."""
    p = np.asarray(pred_boxes, dtype=np.float64)
    g = np.asarray(gt_boxes, dtype=np.float64)
    n = min(len(p), len(g))
    p, g = p[:n], g[:n]

    # Guard against NaN/Inf predictions
    finite_p = np.all(np.isfinite(p), axis=1)
    p_safe = np.where(finite_p[:, None], p, 0.0)

    valid = (g[:, 2] > 0.0) & (g[:, 3] > 0.0)
    if not np.any(valid):
        return dict(
            pr=0.0, npr=0.0, sr_auc=0.0, mean_iou=0.0, mean_err_px=999.0,
            occlusion_mean_iou=None, post_occlusion_mean_iou=None,
            post_occlusion_recovered=None, h_ratio_in_deg=None,
            eval_frames=0, total_frames=int(n),
        )

    ix1 = np.maximum(g[:, 0], p_safe[:, 0])
    iy1 = np.maximum(g[:, 1], p_safe[:, 1])
    ix2 = np.minimum(g[:, 0] + g[:, 2], p_safe[:, 0] + np.maximum(p_safe[:, 2], 0.0))
    iy2 = np.minimum(g[:, 1] + g[:, 3], p_safe[:, 1] + np.maximum(p_safe[:, 3], 0.0))
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = g[:, 2] * g[:, 3] + np.maximum(p_safe[:, 2], 0.0) * np.maximum(p_safe[:, 3], 0.0) - inter + 1e-9
    iou_all = np.where(finite_p, inter / union, 0.0)

    gcx, gcy = g[:, 0] + 0.5 * g[:, 2], g[:, 1] + 0.5 * g[:, 3]
    pcx, pcy = p_safe[:, 0] + 0.5 * p_safe[:, 2], p_safe[:, 1] + 0.5 * p_safe[:, 3]
    dist_all = np.where(finite_p, np.hypot(pcx - gcx, pcy - gcy), 1e6)
    ndist_all = np.where(
        finite_p,
        np.hypot((pcx - gcx) / np.maximum(g[:, 2], 1e-6), (pcy - gcy) / np.maximum(g[:, 3], 1e-6)),
        1e6,
    )

    iou_v = iou_all[valid]
    dist_v = dist_all[valid]
    ndist_v = ndist_all[valid]

    th_sr = np.linspace(0.0, 1.0, 21)
    pr = float(np.mean(dist_v <= float(pr_thresh_px))) * 100.0
    npr = float(np.mean(ndist_v <= float(npr_thresh))) * 100.0
    sr_auc = float(np.mean([(iou_v > t).mean() for t in th_sr])) * 100.0

    occ_iou = None
    post_iou = None
    recovered = None
    h_ratio_in_deg = None
    if deg_range is not None:
        lo, hi = int(deg_range[0]), int(deg_range[1])
        idxs = np.arange(n)
        m_occ = valid & (idxs >= lo) & (idxs <= hi)
        m_post = valid & (idxs > hi)
        occ_iou = float(np.mean(iou_all[m_occ])) if np.any(m_occ) else 0.0
        post_iou = float(np.mean(iou_all[m_post])) if np.any(m_post) else 0.0
        recovered = bool(np.any(iou_all[m_post] >= 0.50)) if np.any(m_post) else False
        if branches is not None and len(branches) >= n:
            deg_b = branches[lo:min(hi + 1, len(branches))]
            if deg_b:
                h_ratio_in_deg = float(sum(1 for b in deg_b if b == 'H') / len(deg_b)) * 100.0

    return dict(
        pr=pr,
        npr=npr,
        sr_auc=sr_auc,
        mean_iou=float(np.mean(iou_v)),
        mean_err_px=float(np.mean(dist_v)),
        occlusion_mean_iou=occ_iou,
        post_occlusion_mean_iou=post_iou,
        post_occlusion_recovered=recovered,
        h_ratio_in_deg=h_ratio_in_deg,
        eval_frames=int(np.sum(valid)),
        total_frames=int(n),
    )


def aggregate_benchmark_summary(per_seq: dict, is_degraded: bool) -> dict:
    """Aggregate per-sequence LasHeR evaluation metrics across the benchmark."""
    keys = sorted(per_seq.keys())
    n = len(keys)
    prs = [per_seq[k]['evaluation']['pr'] for k in keys]
    nprs = [per_seq[k]['evaluation']['npr'] for k in keys]
    srs = [per_seq[k]['evaluation']['sr_auc'] for k in keys]
    ious = [per_seq[k]['evaluation']['mean_iou'] for k in keys]
    errs = [per_seq[k]['evaluation']['mean_err_px'] for k in keys]
    fpss = [per_seq[k]['stats']['fps'] for k in keys]
    total_frames = int(sum(per_seq[k]['stats']['frames'] for k in keys))

    out = dict(
        num_sequences=n,
        total_frames=total_frames,
        pr=float(np.mean(prs)),
        npr=float(np.mean(nprs)),
        sr_auc=float(np.mean(srs)),
        seq_equal_mean_iou=float(np.mean(ious)),
        seq_equal_mean_err_px=float(np.mean(errs)),
        mean_fps=float(np.mean(fpss)),
    )
    if is_degraded:
        occ_ious = [per_seq[k]['evaluation']['occlusion_mean_iou'] for k in keys if per_seq[k]['evaluation']['occlusion_mean_iou'] is not None]
        post_ious = [per_seq[k]['evaluation']['post_occlusion_mean_iou'] for k in keys if per_seq[k]['evaluation']['post_occlusion_mean_iou'] is not None]
        rec_cnt = sum(1 for k in keys if per_seq[k]['evaluation'].get('post_occlusion_recovered'))
        h_ratios = [per_seq[k]['evaluation']['h_ratio_in_deg'] for k in keys if per_seq[k]['evaluation'].get('h_ratio_in_deg') is not None]
        out['occlusion_mean_iou'] = float(np.mean(occ_ious)) if occ_ious else 0.0
        out['post_occlusion_mean_iou'] = float(np.mean(post_ious)) if post_ious else 0.0
        out['recovered_sequences'] = f'{rec_cnt}/{n}'
        out['recovery_rate_pct'] = float(rec_cnt / max(n, 1)) * 100.0
        if h_ratios:
            out['mean_h_ratio_in_deg_pct'] = float(np.mean(h_ratios))
    else:
        out['occlusion_mean_iou'] = None
        out['post_occlusion_mean_iou'] = None
        out['recovered_sequences'] = None
        out['recovery_rate_pct'] = None
    return out
