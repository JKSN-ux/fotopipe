#!/usr/bin/env python3
"""Stage 3 — the corrections a shared LUT can never make.

A LUT maps colour to colour, identically everywhere in the frame. It cannot
know that the face is in shadow or the sky is blown. That needs a mask, and the
mask has to come per image.

macOS ships both masks we need, ANE-accelerated, at full resolution and with no
model download: sky segmentation and foreground/subject lifting. Measured at
182 ms and 62 ms per 12 MP image.

macOS only. Import guarded — the batch runs without it, just without stage 3.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

try:
    import Quartz
    import Vision
    from Foundation import NSURL
    AVAILABLE = True
except ImportError:  # not macOS, or pyobjc missing
    AVAILABLE = False

LUM = np.float32([0.2126, 0.7152, 0.0722])
# kCGImagePropertyOrientationUp — make Vision work on the STORED pixels.
# By default it applies the EXIF rotation, which would hand back a mask turned
# 90° against an ffmpeg pipeline running with -noautorotate.
_UP = 1


def _handler(path: Path, exif_oriented: bool):
    """exif_oriented=True lets Vision rotate as the EXIF says.

    Which one is right depends on what produced the pixels we are about to mask:
    a JPEG goes through ffmpeg with -noautorotate, so the pixels are as stored
    (_UP). A RAW goes through rawpy, which already applied the camera flip, so
    there the mask must be rotated too.
    """
    url = NSURL.fileURLWithPath_(str(path))
    if exif_oriented:
        return Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, {})
    return Vision.VNImageRequestHandler.alloc().initWithURL_orientation_options_(
        url, _UP, {})


def _buffer_to_array(buf) -> np.ndarray:
    """CVPixelBuffer -> uint8 array, via CoreImage.

    Reading the buffer's base address directly needs correct stride and pixel
    format handling and silently yields garbage when either is wrong; letting
    CoreImage render it is both shorter and safe.
    """
    ci = Quartz.CIImage.imageWithCVPixelBuffer_(buf)
    ctx = Quartz.CIContext.contextWithOptions_(None)
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceLinearGray)
    png = ctx.PNGRepresentationOfImage_format_colorSpace_options_(
        ci, Quartz.kCIFormatL8, cs, {})
    if png is None:
        raise RuntimeError("CoreImage konnte die Maske nicht rendern")
    import io
    return np.asarray(Image.open(io.BytesIO(bytes(png))).convert("L"))


def _checked(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    """Reject or repair a mask that does not line up with the graded pixels.

    A silently transposed mask is the worst failure here: it survives a resize
    and lands the correction on the wrong part of the picture.
    """
    if mask is None:
        return None
    if mask.shape[:2] == shape:
        return mask
    if mask.shape[:2] == shape[::-1]:
        return np.rot90(mask)
    if abs(mask.shape[0] / mask.shape[1] - shape[0] / shape[1]) < 0.02:
        return mask  # same aspect, just a different scale — resize handles it
    return None


def sky_mask(path: Path, shape: tuple[int, int], exif_oriented: bool) -> np.ndarray | None:
    h = _handler(path, exif_oriented)
    req = Vision.VNGenerateSkySegmentationRequest.new()
    ok, _ = h.performRequests_error_([req], None)
    res = req.results()
    if not (ok and res):
        return None
    return _checked(_buffer_to_array(res[0].pixelBuffer()), shape)


def subject_mask(path: Path, shape: tuple[int, int],
                 exif_oriented: bool) -> np.ndarray | None:
    h = _handler(path, exif_oriented)
    req = Vision.VNGenerateForegroundInstanceMaskRequest.new()
    ok, _ = h.performRequests_error_([req], None)
    res = req.results()
    if not (ok and res):
        return None
    obs = res[0]
    buf, _err = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
        obs.allInstances(), h, None)
    return _checked(_buffer_to_array(buf), shape) if buf is not None else None


# --------------------------------------------------------------------------


@dataclass
class LocalPlan:
    """What stage 3 decided to do, in plain numbers, so it can be reported.

    Two different tools on purpose: the subject sits in the midtones, where
    gamma is exactly right. The sky sits near white, where gamma does almost
    nothing (0.97 ** 1.69 is still 0.95) — there a gain is the honest lever.
    """
    subject_gamma: float = 1.0
    sky_gain: float = 1.0
    subject_share: float = 0.0
    sky_share: float = 0.0

    @property
    def active(self) -> bool:
        return abs(self.subject_gamma - 1) > 0.01 or abs(self.sky_gain - 1) > 0.005

    def describe(self) -> str:
        bits = []
        if abs(self.subject_gamma - 1) > 0.01:
            d = "aufgehellt" if self.subject_gamma > 1 else "abgedunkelt"
            bits.append(f"Motiv {d} (Gamma {self.subject_gamma:.2f})")
        if abs(self.sky_gain - 1) > 0.005:
            bits.append(f"Himmel {(1 - self.sky_gain) * 100:.0f}% zurueckgenommen")
        return ", ".join(bits)


@dataclass
class LocalTarget:
    subject_p50: float = 122.0   # a face should sit a little above mid grey
    sky_p95: float = 232.0       # keep some drawing in the sky
    strength: float = 0.7        # how much of the computed correction to apply
    max_gamma: float = 1.7       # hard cap — beyond this it stops looking real
    min_share: float = 0.015     # ignore masks covering almost nothing
    min_sky_gain: float = 0.80   # floor for the sky pull-down
    feather: float = 0.004       # blur radius as a fraction of the long edge


def plan(rgb: np.ndarray, sky: np.ndarray | None, subject: np.ndarray | None,
         tgt: LocalTarget) -> LocalPlan:
    """Decide the corrections from the ALREADY graded pixels."""
    lum = rgb @ LUM
    p = LocalPlan()

    def gamma_for(current: float, want: float) -> float:
        c = float(np.clip(current / 255, 0.02, 0.98))
        w = float(np.clip(want / 255, 0.02, 0.98))
        g = np.log(c) / np.log(w)                      # eq convention: in^(1/g)
        g = 1 + (g - 1) * tgt.strength                 # damped
        return float(np.clip(g, 1 / tgt.max_gamma, tgt.max_gamma))

    if subject is not None:
        m = subject > 127
        p.subject_share = float(m.mean())
        if p.subject_share > tgt.min_share:
            cur = float(np.percentile(lum[m], 50))
            # only ever lift the subject; darkening a face is not a fix
            if cur < tgt.subject_p50:
                p.subject_gamma = max(1.0, gamma_for(cur, tgt.subject_p50))

    if sky is not None:
        m = sky > 127
        p.sky_share = float(m.mean())
        if p.sky_share > tgt.min_share:
            cur = float(np.percentile(lum[m], 95))
            # Only ever pull the sky down; brightening it adds nothing. A gain,
            # not a gamma — see LocalPlan.
            if cur > tgt.sky_p95:
                gain = tgt.sky_p95 / max(cur, 1.0)
                gain = 1 + (gain - 1) * tgt.strength
                p.sky_gain = float(np.clip(gain, tgt.min_sky_gain, 1.0))
    return p


def _feathered(mask: np.ndarray, shape: tuple[int, int], radius: float) -> np.ndarray:
    im = Image.fromarray(mask)
    if im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.BILINEAR)
    if radius >= 0.5:
        im = im.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(im, np.float32)[..., None] / 255.0


def apply(rgb: np.ndarray, sky: np.ndarray | None, subject: np.ndarray | None,
          p: LocalPlan, tgt: LocalTarget) -> np.ndarray:
    """Blend gamma-shifted versions in through the feathered masks."""
    if not p.active:
        return rgb
    out = rgb.astype(np.float32) / 255.0
    radius = max(rgb.shape[:2]) * tgt.feather

    if subject is not None and abs(p.subject_gamma - 1) > 0.01:
        w = _feathered(subject, rgb.shape[:2], radius)
        out = out * (1 - w) + np.clip(out, 0, 1) ** (1.0 / p.subject_gamma) * w
    if sky is not None and abs(p.sky_gain - 1) > 0.005:
        w = _feathered(sky, rgb.shape[:2], radius)
        out = out * (1 - w) + np.clip(out * p.sky_gain, 0, 1) * w
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
