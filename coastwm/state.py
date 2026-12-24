"""A single state owner with copyable cache and explicit unavailable quantities."""
from dataclasses import dataclass, field
import copy
import random
from typing import Protocol

from .common import array_hash, require
from .geometry import box_to_normalized, valid_box


def tree_fingerprint(tree):
    import hashlib
    import json
    def encode(value):
        if hasattr(value, 'detach'):
            return ['tensor', array_hash(value.detach().cpu().numpy())]
        if hasattr(value, 'dtype') and hasattr(value, 'shape'):
            return ['array', array_hash(value)]
        if isinstance(value, dict):
            return {str(key): encode(item) for key, item in sorted(value.items())}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value
    return hashlib.sha256(json.dumps(encode(tree), sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass
class TrackingState:
    time: int
    phase: str
    box_xywh: tuple
    image_hw: tuple
    template: object
    template_fingerprint: str
    history: list = field(default_factory=list)
    cache: dict = field(default_factory=dict)
    motion_memory: object = None
    scene_memory: object = None
    background: object = None
    distribution: object = None
    covariance: object = None
    identity_probability: object = None
    scr: object = None
    mode: str = 'measurement_only_unverified_identity'
    transition: str = 'initialization'

    @property
    def normalized(self):
        return box_to_normalized(self.box_xywh, self.image_hw)

    def clone(self):
        return copy.deepcopy(self)

    def summary(self):
        return {'time': self.time, 'phase': self.phase, 'box_rgb_xywh': list(self.box_xywh),
                'state_normalized_cx_cy_logw_logh': list(self.normalized),
                'mode': self.mode, 'transition': self.transition,
                'distribution_available': self.distribution is not None,
                'covariance_available': self.covariance is not None,
                'identity_probability': self.identity_probability, 'scr': self.scr,
                'template_fingerprint': self.template_fingerprint,
                'scene_source_time': self.cache.get('scene_source_time'),
                'time_unit': 'logical_frame_step; physical timestamps unavailable'}


class Predictor(Protocol):
    def predict(self, posterior: TrackingState, next_time: int) -> TrackingState: ...


class CompatibilityCarry:
    """Reproduce last-box search; this is explicitly not a learned WM prediction."""
    def predict(self, posterior, next_time):
        require(posterior.phase == 'posterior' and next_time == posterior.time + 1,
                'Transition requires previous posterior and the next logical frame')
        prior = posterior.clone()
        prior.time, prior.phase = next_time, 'prior'
        prior.transition = 'compatibility_carry_without_WM'
        return prior


@dataclass
class Snapshot:
    state: TrackingState
    python_rng: object
    numpy_rng: object
    torch_cpu_rng: object = None
    torch_cuda_rng: object = None

    @classmethod
    def capture(cls, state, torch_module=None):
        import numpy as np
        return cls(state.clone(), random.getstate(), copy.deepcopy(np.random.get_state()),
                   None if torch_module is None else torch_module.get_rng_state().clone(),
                   None if torch_module is None else [v.clone() for v in torch_module.cuda.get_rng_state_all()])

    def clone(self):
        return copy.deepcopy(self)

    def restore_rng(self, torch_module=None):
        import numpy as np
        random.setstate(self.python_rng)
        np.random.set_state(copy.deepcopy(self.numpy_rng))
        if self.torch_cpu_rng is not None:
            require(torch_module is not None, 'Torch RNG restoration requires its runtime')
            torch_module.set_rng_state(self.torch_cpu_rng)
            torch_module.cuda.set_rng_state_all(self.torch_cuda_rng)


class StateOwner:
    def __init__(self, state):
        require(state.phase == 'posterior' and valid_box(state.box_xywh), 'Invalid initialization state')
        self.state = state
        self._template_fingerprint = state.template_fingerprint

    def propose(self, prior, observation):
        require(prior.phase == 'prior' and prior.time == self.state.time + 1,
                'Observation must correct the current prior')
        require(observation['time'] == prior.time, 'Observation/prior time mismatch')
        require(valid_box(observation['box_xywh']), 'Invalid observation candidate')
        keep, update = prior.clone(), prior.clone()
        for branch in (keep, update):
            branch.phase = 'posterior'
            branch.scene_memory = copy.deepcopy(observation['features'])
            branch.cache['scene_source_time'] = prior.time
        keep.mode = 'prediction_only_without_WM'
        keep.transition = 'H_keep_current_prior'
        update.box_xywh = tuple(observation['box_xywh'])
        update.mode = 'measurement_only_unverified_identity'
        update.transition = 'U_unconditional_compatibility_update'
        for branch in (keep, update):
            branch.history.append({'time': branch.time, 'box_xywh': list(branch.box_xywh),
                                   'transition': branch.transition})
        return {'H': keep, 'U': update}

    def commit(self, candidate):
        require(candidate.phase == 'posterior' and candidate.time == self.state.time + 1,
                'Only a next-time posterior may be committed once')
        require(candidate.template_fingerprint == self._template_fingerprint
                and tree_fingerprint(candidate.template) == self._template_fingerprint,
                'Fixed identity template changed')
        require(valid_box(candidate.box_xywh), 'Invalid committed box')
        # Detach ownership from every unselected branch, caller cache and snapshot.
        self.state = candidate.clone()
