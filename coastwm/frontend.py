"""Stateless LightFC-X cross-modal observation adapter."""

import copy
import importlib
from pathlib import Path
import sys

from .common import array_hash, require
from .geometry import CropSpec


def default_lightfcx_source() -> Path:
    """Locate the embedded packages/lightfcx source directory."""
    repo_root = Path(__file__).resolve().parents[1]
    embedded = repo_root / 'packages' / 'lightfcx'
    if embedded.is_dir():
        return embedded
    raise FileNotFoundError(f'LightFC-X source directory not found at {embedded}; pass --lightfcx-source.')


def _safe_torch_load(torch_mod, weights_path: Path, map_location='cpu'):
    try:
        return torch_mod.load(str(weights_path), map_location=map_location, weights_only=True)
    except TypeError:
        return torch_mod.load(str(weights_path), map_location=map_location)


class LightFCObservation:
    """Frozen LightFC-X RGB-T observer (9.56M parameters)."""

    def __init__(self, weights, source=None, device: str = 'cuda'):
        import torch
        import yaml
        from easydict import EasyDict

        self.device = torch.device(device if (device != 'cuda' or torch.cuda.is_available()) else 'cpu')
        source_path = Path(source).resolve() if source is not None else default_lightfcx_source().resolve()
        weights_path = Path(weights).resolve()
        require(weights_path.is_file(), f'LightFC-X checkpoint not found: {weights_path}')

        sys.dont_write_bytecode = True
        if str(source_path) not in sys.path:
            sys.path.insert(0, str(source_path))

        models = importlib.import_module('lib.models.lightfcx.trackerModel_lightfc')
        require(
            Path(models.__file__).resolve() == source_path / 'lib/models/lightfcx/trackerModel_lightfc.py',
            f'Unexpected LightFC model import origin: {models.__file__}',
        )
        self.tracker_module = importlib.import_module('lib.test.tracker.rgbter_light')
        require(
            Path(self.tracker_module.__file__).resolve() == source_path / 'lib/test/tracker/rgbter_light.py',
            f'Unexpected tracker import origin: {self.tracker_module.__file__}',
        )

        cfg_path = source_path / 'experiments/lightfcx/RGBT_baseline_ep45.yaml'
        self.cfg = EasyDict(yaml.safe_load(cfg_path.read_text(encoding='utf-8')))
        require(
            self.cfg.MODEL.NETWORK == 'RGBTer_lightfc' and not self.cfg.TEST.get('USE_UPDATE', False),
            'Expected fixed-template RGBTer_lightfc config',
        )

        self.torch = torch
        self.network = models.RGBTer_lightfc(cfg=self.cfg, env_num=None, training=False)
        checkpoint = _safe_torch_load(torch, weights_path, map_location='cpu')
        state_dict = checkpoint['net'] if isinstance(checkpoint, dict) and 'net' in checkpoint else checkpoint
        result = self.network.load_state_dict(state_dict, strict=True)
        require(not result.missing_keys and not result.unexpected_keys, 'LightFC-X state_dict strict load failed')

        self.network = self.network.to(self.device).eval()
        for p in self.network.parameters():
            p.requires_grad_(False)

        self.sample_target = self.tracker_module.sample_target
        self.clip_box = self.tracker_module.clip_box
        self.preprocessor = self.tracker_module.Preprocessor()
        feat_size = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = self.tracker_module.hann2d(
            torch.tensor([feat_size, feat_size]).long(), centered=True
        ).to(self.device)
        self.strict_load = True

    def crop(self, image, window: CropSpec):
        patch, scale, mask = self.sample_target(
            image, list(window.anchor_xywh), window.factor, output_sz=window.output_size
        )
        require(
            tuple(image.shape[:2]) == window.image_hw and scale == window.resize_factor,
            'Actual crop differs from the supplied search window',
        )
        witness = {
            'input_anchor_xywh': list(window.anchor_xywh),
            'resize_factor': scale,
            'patch_sha256': array_hash(patch),
            'padding_mask_sha256': array_hash(mask),
        }
        tensor_pack = self.preprocessor.process(patch, mask)
        tensor_pack.tensors = tensor_pack.tensors.to(self.device)
        return tensor_pack, witness, mask

    def initialize(self, image, box):
        cfg = self.cfg.TEST
        window = CropSpec.make(box, image.shape[:2], cfg.TEMPLATE_FACTOR, cfg.TEMPLATE_SIZE)
        template, witness, _ = self.crop(image, window)
        with self.torch.no_grad():
            features = self.network.forward_backbone([template.tensors[:, :3], template.tensors[:, 3:]])
        return copy.deepcopy(features), {'crop': window.metadata(), 'witness': witness}

    def observe(self, image, template_features, window: CropSpec, time: int):
        import numpy as np

        search, witness, mask = self.crop(image, window)
        captured = []

        def capture(module, inputs):
            require(len(inputs) == 1 and self.torch.is_tensor(inputs[0]), 'Unexpected localization-head input')
            captured.append(inputs[0].detach().clone())

        handle = self.network.head.register_forward_pre_hook(capture)
        try:
            with self.torch.no_grad():
                output = self.network.forward_track(
                    template=template_features,
                    search=[search.tensors[:, :3], search.tensors[:, 3:]],
                )
                require(len(captured) == 1, 'Expected one pre-head fusion feature tensor')
                response = self.output_window * output['score_map']
                boxes = self.network.head.cal_bbox(
                    response, output['size_map'], output['offset_map']
                ).view(-1, 4)
                crop_box = (boxes.mean(dim=0) * window.output_size / window.resize_factor).tolist()
                cx, cy, w, h = crop_box
                ox, oy = window.legacy_origin_xy
                unclipped = [cx + ox - w / 2, cy + oy - h / 2, w, h]
                box = self.clip_box(unclipped, *window.image_hw, margin=10)
        finally:
            handle.remove()

        arrays = {
            name: output[name].detach().cpu().numpy().copy()
            for name in ('score_map', 'size_map', 'offset_map')
        }
        arrays.update(
            fusion_pre_head=captured[0].cpu().numpy().copy(),
            response_hann=response.detach().cpu().numpy().copy(),
            candidates_crop_normalized_cxcywh=boxes.detach().cpu().numpy().copy(),
            padding_mask=mask.copy(),
        )
        for name, value in arrays.items():
            require(np.isfinite(value).all(), f'Non-finite observation artifact: {name}')
            require(
                value.dtype == (np.bool_ if name == 'padding_mask' else np.float32),
                f'Unexpected observation dtype: {name}={value.dtype}',
            )
        require(
            arrays['fusion_pre_head'].shape == (1, 416, 16, 16),
            f"Unexpected fusion shape: {arrays['fusion_pre_head'].shape}",
        )

        raw_candidates = [
            window.crop_box_to_image(candidate * window.output_size, 'upstream_continuous')
            for candidate in arrays['candidates_crop_normalized_cxcywh']
        ]
        return {
            'time': time,
            'box_xywh': box,
            'box_unclipped_xywh': unclipped,
            'raw_score_max': float(output['score_map'].max().cpu().numpy()),
            'candidates_full_rgb_xywh': raw_candidates,
            'features': arrays['fusion_pre_head'],
            'artifacts': arrays,
            'crop': window.metadata(),
            'witness': witness,
            'identity_probability': None,
            'covariance': None,
            'scr': None,
            'score_semantics': 'raw head response',
        }
