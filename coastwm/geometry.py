"""RGB image-edge boxes; actual crop pixel centers and legacy readout are explicit."""
from dataclasses import asdict, dataclass
import math

from .common import require


def valid_box(box):
    return len(box) == 4 and all(math.isfinite(float(v)) for v in box) and box[2] > 0 and box[3] > 0


def box_to_normalized(box, hw):
    require(valid_box(box) and min(hw) > 0, 'Invalid box/image dimensions')
    x, y, w, h = box
    height, width = hw
    return ((x + w / 2) / width, (y + h / 2) / height, math.log(w / width), math.log(h / height))


def normalized_to_box(value, hw):
    require(len(value) == 4 and all(math.isfinite(float(v)) for v in value) and min(hw) > 0,
            'Invalid normalized state')
    height, width = hw
    cx, cy, lw, lh = value
    w, h = math.exp(lw) * width, math.exp(lh) * height
    box = (cx * width - w / 2, cy * height - h / 2, w, h)
    require(valid_box(box), 'Invalid decoded state')
    return box


@dataclass(frozen=True)
class CropSpec:
    anchor_xywh: tuple
    image_hw: tuple
    factor: float
    output_size: int
    side: int
    origin_xy: tuple
    padding_lrtb: tuple

    @classmethod
    def make(cls, box, hw, factor, output_size):
        require(valid_box(box) and min(hw) > 0 and factor > 0 and output_size > 0,
                'Invalid crop specification')
        x, y, w, h = box
        side = math.ceil(math.sqrt(w * h) * factor)
        require(side > 0, 'Empty crop')
        x1, y1 = round(x + w / 2 - side / 2), round(y + h / 2 - side / 2)
        height, width = hw
        # Preserve the upstream +1 at right/bottom, including the last-pixel mask.
        pads = (max(0, -x1), max(x1 + side - width + 1, 0),
                max(0, -y1), max(y1 + side - height + 1, 0))
        return cls(tuple(box), tuple(hw), float(factor), int(output_size), side, (x1, y1), pads)

    @property
    def resize_factor(self):
        return self.output_size / self.side

    @property
    def legacy_origin_xy(self):
        x, y, w, h = self.anchor_xywh
        half_side = 0.5 * self.output_size / self.resize_factor
        return x + w / 2 - half_side, y + h / 2 - half_side

    def crop_box_to_image(self, cxcywh, convention):
        require(valid_box(cxcywh), 'Invalid crop center/size box')
        require(convention in ('upstream_continuous', 'raster_edges'), 'Explicit readout convention required')
        origin = self.legacy_origin_xy if convention == 'upstream_continuous' else self.origin_xy
        cx, cy, w, h = (float(v) / self.resize_factor for v in cxcywh)
        return [origin[0] + cx - w / 2, origin[1] + cy - h / 2, w, h]

    def image_box_to_crop(self, xywh):
        require(valid_box(xywh), 'Invalid image box')
        x, y, w, h = xywh
        scale = self.resize_factor
        return [(x - self.origin_xy[0]) * scale, (y - self.origin_xy[1]) * scale, w * scale, h * scale]

    def pixel_center_to_image(self, uv):
        # cv2.resize uses half-pixel sampling. Boxes above instead use image edges.
        return tuple((float(v) + 0.5) / self.resize_factor - 0.5 + origin
                     for v, origin in zip(uv, self.origin_xy))

    def metadata(self):
        value = asdict(self)
        value.update(resize_factor=self.resize_factor, legacy_origin_xy=self.legacy_origin_xy,
                     legacy_minus_raster_xy=[a - b for a, b in zip(self.legacy_origin_xy, self.origin_xy)],
                     box_readout='upstream_continuous', box_coordinates='RGB full-image xywh edges',
                     pixel_sampling='(u+0.5)/resize_factor-0.5+raster_origin',
                     ir_mapping='same numerical crop, baseline compatibility; registration not verified')
        return value
