"""VTUAV aerial RGB-T benchmark sequence loader."""

from pathlib import Path
import re

import cv2
import numpy as np

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def _natural_key(path: Path):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r'(\d+)', path.name)]


def _parse_xywh_file(path: Path) -> list:
    boxes = []
    for ln in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        s = ln.strip()
        if not s:
            continue
        vals = [float(x) for x in re.split(r'[\s,;]+', s) if x]
        if len(vals) >= 4:
            boxes.append(vals[:4])
    return boxes


def discover_vtuav_sequences(dataset_root, seq_list_file=None) -> list:
    """Find VTUAV sequence directories containing rgb/ and ir/ frames."""
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f'VTUAV dataset root not found: {root}')

    wanted = None
    if seq_list_file:
        p = Path(seq_list_file)
        if p.is_file():
            wanted = [ln.strip() for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]

    candidates = []
    if wanted is not None:
        for name in wanted:
            sd = root / name
            if sd.is_dir():
                candidates.append(sd)
    else:
        for sd in sorted(root.iterdir()):
            if sd.is_dir() and (sd / 'rgb').is_dir() and (sd / 'ir').is_dir():
                candidates.append(sd)

    if not candidates:
        raise RuntimeError(f'No VTUAV sequence folders with rgb/ and ir/ found under {root}')
    return candidates


class VTUAVSequence:
    """Reader for a single VTUAV sequence with paired RGB/IR frames and sparse annotations."""

    def __init__(self, seq_dir: Path):
        self.seq_dir = Path(seq_dir)
        self.name = self.seq_dir.name
        self.rgb_files = sorted(
            [p for p in (self.seq_dir / 'rgb').iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
            key=_natural_key,
        )
        self.ir_files = sorted(
            [p for p in (self.seq_dir / 'ir').iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
            key=_natural_key,
        )
        if not self.rgb_files or not self.ir_files:
            raise RuntimeError(f'Missing image frames in VTUAV sequence: {self.seq_dir}')

        self.n_frames = min(len(self.rgb_files), len(self.ir_files))
        self.rgb_files = self.rgb_files[: self.n_frames]
        self.ir_files = self.ir_files[: self.n_frames]

        self.gt_v = _parse_xywh_file(self.seq_dir / 'rgb.txt')
        self.gt_i = _parse_xywh_file(self.seq_dir / 'ir.txt')
        if not self.gt_v:
            raise RuntimeError(f'Missing rgb.txt annotation in {self.seq_dir}')

        first = cv2.imread(str(self.rgb_files[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError(f'Failed to decode initial frame: {self.rgb_files[0]}')
        self.hw = (int(first.shape[0]), int(first.shape[1]))
        self.initial_box = [float(v) for v in self.gt_v[0]]

    def __len__(self):
        return self.n_frames

    def frame(self, t: int):
        rgb = cv2.imread(str(self.rgb_files[t]), cv2.IMREAD_COLOR)
        ir = cv2.imread(str(self.ir_files[t]), cv2.IMREAD_COLOR)
        if rgb is None or ir is None:
            raise RuntimeError(f'Failed to decode frame {t}: {self.rgb_files[t]}')
        if ir.shape[:2] != rgb.shape[:2]:
            ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        img6 = np.concatenate([cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)], axis=2)
        return self.rgb_files[t].stem, img6
