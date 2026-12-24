# -*- coding: utf-8 -*-
"""CoastWM: Cross-Modal Outage-Aware Spatiotemporal World Model for Visible-Thermal Tracking."""

from .checkpoint import export_pt_to_safetensors, fingerprint_module, load_coastwm_state_dict
from .models.world_model import CoastWMModel
from .tracker import VARIANT_SPECS, CoastWMTracker

__version__ = '1.0.0'
__all__ = [
    'CoastWMTracker',
    'CoastWMModel',
    'VARIANT_SPECS',
    'load_coastwm_state_dict',
    'export_pt_to_safetensors',
    'fingerprint_module',
]
