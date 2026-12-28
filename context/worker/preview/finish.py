"""Single quiet, locked-camera Wan I2V preview. Each call returns bytes + private QA."""
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import mp4
from .ifnet import IFNet
from .quality import Reviewer, verify


def rgb_from_yuv(packed, device):
    n, _, w = packed.shape
    h = packed.shape[1]*2//3
    x = torch.tensor(packed, device=device).float()
    y = (x[:, :h, :]-16)/219
    uv = x[:, h:, :].reshape(n, 2, h//2, w//2)
    cb, cr = ((F.interpolate(uv, scale_factor=2, mode="bilinear", align_corners=False)-128)/224).unbind(1)
    return torch.stack([y+1.5748*cr, y-.187324*cb-.468124*cr, y+1.8556*cb], 1).clamp_(0, 1)


def pixels(x):
    return x.mul(255).round_().byte().permute(0, 2, 3, 1).contiguous().cpu().numpy()


def i420(rgb):
    n, _, h, w = rgb.shape
    r, g, b = rgb.unbind(1)
    y = .2126*r+.7152*g+.0722*b
    uv = torch.stack([(b-y)/1.8556, (r-y)/1.5748], dim=1)
    uv = F.avg_pool2d(uv, 2).reshape(n, h//2, w)
    return torch.cat([y*219+16, uv*224+128], 1).round_().byte()


def linear(rgb):
    return torch.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055).pow(2.4))


def srgb(x):
    return torch.where(x <= .0031308, x*12.92, 1.055*x.clamp_min(0).pow(1/2.4)-.055)


def exposure(source):
    # The template's unclipped upper-wall patch. Other sets require their own masks.
    _, _, h, w = source.shape
    # Give the large patch more weight. Never use the independent QA patch here.
    levels = []
    for x, y, r, b in ((10, 8, 290, 64), (394, 60, 470, 90)):
        patch = source[:, :, round(y*h/848):round(b*h/848), round(x*w/480):round(r*w/480)]
        luma = (linear(patch).mean((2, 3)) * source.new_tensor([.2126, .7152, .0722])).sum(1)
        levels.append(luma.cpu().numpy())
    levels = np.array(levels)
    if np.any((levels < .01) | (levels > .95)) or np.ptp(np.log2(levels), axis=1).max() > .5:
        raise ValueError("exposure reference is unstable or clipped")
    u = .67*np.log2(levels[0]) + .33*np.log2(levels[1])
    ev = np.clip(np.median(u)-u, -.18, .18)
    for i in range(1, len(ev)):
        ev[i] = np.clip(ev[i], ev[i-1]-.07, ev[i-1]+.07)
    return ev


def apply_gain(x, ev):
    x = linear(x)
    gain = torch.exp2(x.new_tensor(ev).view(-1, 1, 1, 1))
    z = ((x.amax(1, keepdim=True)-.7)/.3).clamp_(0, 1)
    x *= gain-(gain-1).clamp_min(0)*z.square()*(3-2*z)
    return srgb(x).clamp_(0, 1)


def lanczos_weights(length, out, visible, device):
    # Pixel centers. Use 477 source columns at 480x848, retaining the fractional offset.
    centers = (torch.arange(out, device=device)+.5)*visible/out+(length-visible)/2-.5
    raw = centers.floor().long()[:, None]+torch.arange(-3, 5, device=device)
    delta = centers[:, None]-raw
    coeff = torch.sinc(delta)*torch.sinc(delta/4)
    coeff /= coeff.sum(1, keepdim=True)
    return raw.clamp(0, length-1).T.contiguous(), coeff.T.contiguous()


def resize_axis(x, weights, dim):
    ids, coeff = weights
    shape = [1]*x.ndim
    shape[dim] = -1
    out = x.index_select(dim, ids[0])*coeff[0].view(shape)
    for j in range(1, 8):
        out.addcmul_(x.index_select(dim, ids[j]), coeff[j].view(shape))
    return out


def schedule(count):
    if count not in (81, 129):
        raise ValueError("expected 81 or 129 source frames")
    return [divmod(2*j, 3) for j in range((count-1)*3//2)]


class Preview:
    def __init__(self, directory, device="cuda"):
        path = Path(directory)
        verify(path)
        self.qa = Reviewer(path)
        self.device = torch.device(device)
        self.net = IFNet()
        weights = torch.load(path/"flownet.pkl", map_location="cpu", weights_only=True)
        weights = {k.removeprefix("module."): v for k, v in weights.items()
                   if not k.removeprefix("module.").startswith(("teacher.", "caltime."))}
        self.net.load_state_dict(weights, strict=True)
        self.net.to(self.device).eval()
        self.sync()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def convert(self, blob, *, audit_input=False, anchor=None):
        return self._convert(blob, None, audit_input, anchor)

    @torch.inference_mode()
    def convert_rgb(self, frames, *, anchor, audit_input=True):
        """Private in-process handoff from the Wan VAE. No intermediate codec loss."""
        if (not isinstance(frames, np.ndarray) or frames.dtype != np.uint8 or
                frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] not in (81, 129) or
                frames.shape[1:3] not in ((848, 480), (1024, 576), (1280, 720)) or anchor is None):
            raise ValueError("expected a supported RGB sequence and independent portrait")
        return self._convert(None, frames, audit_input, anchor)

    @torch.inference_mode()
    def _convert(self, blob, frames, audit_input, anchor):
        started = tick = time.perf_counter()
        times = {}

        def mark(key):
            nonlocal tick
            self.sync()
            now = time.perf_counter()
            times[key] = round((now-tick)*1000, 3)
            tick = now

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if frames is None:
            packed = mp4.decode(blob, 16)
            source = rgb_from_yuv(packed, self.device)
            del packed
            mark("decode")
        else:
            source = torch.tensor(frames, device=self.device).permute(0,3,1,2).contiguous().float().div_(255)
            mark("rgb_transfer")
        n, _, h, w = source.shape
        schedule_out = schedule(n)
        if anchor is None:
            anchor = pixels(source[:1])[0]
            reference_type = "source_F000"
        else:
            reference_type = "supplied_anchor"
        count, score, reference, _ = self.qa.face(anchor)
        if count != 1 or score < .85:
            raise ValueError("unusable single-person anchor")
        mark("reference")
        report = {"reference": reference_type, "rife": "4.26 / pinned 45c7f741",
                  "interpolated": n-1, "width": 720, "height": 1280}
        if audit_input:
            report["before"], report["before_rows"] = self.qa.review(pixels(source), 16, reference)
            mark("input_qa")
        ev = exposure(source)
        for i in range(0, n, 8):
            source[i:i+8] = apply_gain(source[i:i+8], ev[i:i+8])
        report["ev"] = ev.tolist()
        mark("exposure")
        pad = (0, -w % 64, 0, -h % 64)
        padded = F.pad(source, pad, mode="reflect")
        target = source.new_empty((len(schedule_out), 3, h, w))
        for j, (index, third) in enumerate(schedule_out):
            if not third:
                target[j].copy_(source[index])
            else:
                pair = padded[index:index+2].flatten(0, 1).unsqueeze(0)
                pred = self.net(pair, timestep=third/3, scale_list=[16, 8, 4, 2, 1])[2][-1]
                target[j].copy_(pred[0, :, :h, :w])
        del source, padded
        mark("rife")
        if not torch.isfinite(target).all():
            raise ValueError("non-finite RIFE result")
        xweights = lanczos_weights(w, 720, 9*h/16, self.device)
        yweights = lanczos_weights(h, 1280, h, self.device)
        yuv = np.empty((len(target), 1920, 720), np.uint8)
        for i in range(0, len(target), 8):
            x = linear(target[i:i+8].clamp(0, 1))
            out = resize_axis(resize_axis(x, xweights, 3), yweights, 2)
            yuv[i:i+8] = i420(srgb(out.clamp_(0, 1))).cpu().numpy()
        del target
        mark("lanczos_and_i420")
        output = mp4.encode(yuv)
        del yuv
        mark("encode_mux")
        decoded = mp4.decode(output, 24)
        if len(decoded) != len(schedule_out):
            raise ValueError("failed export validation")
        rgb = np.empty((len(decoded), 1280, 720, 3), np.uint8)
        for i in range(0, len(decoded), 8):
            rgb[i:i+8] = pixels(rgb_from_yuv(decoded[i:i+8], self.device))
        mark("verify_decode")
        report["after"], report["after_rows"] = self.qa.review(rgb, 24, reference)
        mark("delivery_qa")
        report["timings_ms"] = times
        report["total_ms"] = round((tick-started)*1000, 3)
        report["gpu"] = (torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU")
        if self.device.type == "cuda":
            report["max_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            report["max_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
        return output, report
