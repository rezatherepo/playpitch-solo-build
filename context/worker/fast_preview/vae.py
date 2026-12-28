"""Controlled Wan 2.1/2.2 VAE wrapper with FP32 baseline, opt-in BF16, tiling, and numerical QA.

Priority 3A.1 improvements:
  - Avoids unnecessary GPU->CPU clip copies and duplicate GPU float32 buffers during warm
    GPU RGB handoff: hands off quantized `uint8` `[T, 3, H, W]` directly on GPU (`return_gpu_uint8=True`)
    and copies to CPU only when `return_cpu_uint8=True` (e.g. `audit_input=True`, CPU RGB hashing,
    or CPU handoff fallback).
  - Never describes the handoff as "zero-copy" (one GPU uint8->float32 cast allocation occurs in the
    finisher before linear-light exposure and RIFE float32 inference).
  - Supports clean `shutdown()` releasing VAE model references.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class VAEConfig:
    precision: str = "fp32"  # "fp32" (baseline) | "bf16" (opt-in experimental)
    tiling: str = "off"  # "off" | "on" | "auto_on_oom"
    residency: str = "resident"  # "resident" | "offload_cpu"

    def torch_dtype(self) -> torch.dtype:
        if self.precision == "fp32":
            return torch.float32
        if self.precision == "bf16":
            return torch.bfloat16
        raise ValueError(f"Unsupported VAE precision {self.precision!r}; expected 'fp32' or 'bf16'")


INTENTIONAL_FP32_VAE_OPS: tuple[str, ...] = (
    "latent_mean_std_normalization_fp32",
    "latent_denormalization_fp32",
    "post_decode_clamp_luma_stats_fp32",
)


def dtype_to_precision_label(dtype: torch.dtype) -> str:
    if dtype == torch.float32:
        return "fp32"
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    return str(dtype)


class VAEWrapper:
    """Manages Wan AutoencoderKLWan residency, precision, safe tiling, and independent dtype telemetry."""

    def __init__(self, vae: Any, *, device: torch.device | str = "cuda", config: VAEConfig | None = None) -> None:
        self.vae = vae
        self.device = torch.device(device)
        self.config = config or VAEConfig()
        self.dtype = self.config.torch_dtype()
        self.tiling_enabled = False
        self._last_encode_obs: dict[str, Any] | None = None
        self._last_decode_obs: dict[str, Any] | None = None

        self.vae.eval().requires_grad_(False)
        if self.config.tiling == "on":
            self.enable_tiling()
        else:
            self.disable_tiling()

        if self.config.residency == "resident":
            self.vae.to(device=self.device, dtype=self.dtype)
        else:
            self.vae.to(device="cpu", dtype=self.dtype)

    def reset_observations(self) -> None:
        """Reset per-render encode/decode dtype observations before a new render."""
        self._last_encode_obs = None
        self._last_decode_obs = None

    def inspect_module_dtypes(self) -> dict[str, Any]:
        """Independently inspect live VAE parameter and buffer dtypes without trusting config."""
        param_dtypes: dict[str, int] = {}
        buffer_dtypes: dict[str, int] = {}
        floating_param_precs: set[str] = set()
        floating_buffer_precs: set[str] = set()

        if self.vae is not None:
            for _, p in self.vae.named_parameters():
                key = str(p.dtype)
                param_dtypes[key] = param_dtypes.get(key, 0) + 1
                if p.is_floating_point():
                    floating_param_precs.add(dtype_to_precision_label(p.dtype))
            for _, b in self.vae.named_buffers():
                key = str(b.dtype)
                buffer_dtypes[key] = buffer_dtypes.get(key, 0) + 1
                if b.is_floating_point():
                    floating_buffer_precs.add(dtype_to_precision_label(b.dtype))

        return {
            "parameter_dtypes": dict(sorted(param_dtypes.items())),
            "buffer_dtypes": dict(sorted(buffer_dtypes.items())),
            "floating_parameter_precisions": sorted(floating_param_precs),
            "floating_buffer_precisions": sorted(floating_buffer_precs),
        }

    def observed_precision_summary(self) -> dict[str, Any]:
        """Compute independent runtime VAE precision observation across params, buffers, encode, and decode."""
        live = self.inspect_module_dtypes()
        observed_labels: set[str] = set()
        observed_labels.update(live["floating_parameter_precisions"])
        observed_labels.update(live["floating_buffer_precisions"])

        enc = self._last_encode_obs
        dec = self._last_decode_obs
        if enc is not None:
            observed_labels.update(enc["floating_parameter_precisions"])
            observed_labels.update(enc["floating_buffer_precisions"])
            observed_labels.add(enc["encode_input_precision"])
            observed_labels.add(enc["encode_output_precision"])
        if dec is not None:
            observed_labels.update(dec["floating_parameter_precisions"])
            observed_labels.update(dec["floating_buffer_precisions"])
            observed_labels.add(dec["decode_input_precision"])
            observed_labels.add(dec["decode_output_precision"])

        if enc is None and dec is None:
            effective_precision = "unobserved"
        elif not observed_labels:
            effective_precision = "unknown"
        elif len(observed_labels) == 1:
            effective_precision = next(iter(observed_labels))
        else:
            effective_precision = "mixed:" + "+".join(sorted(observed_labels))

        return {
            "requested_precision": self.config.precision,
            "effective_execution_precision": effective_precision,
            "parameter_dtypes": live["parameter_dtypes"],
            "buffer_dtypes": live["buffer_dtypes"],
            "floating_parameter_precisions": live["floating_parameter_precisions"],
            "floating_buffer_precisions": live["floating_buffer_precisions"],
            "encode_observed": enc is not None,
            "encode_input_dtype": enc["encode_input_dtype"] if enc is not None else None,
            "encode_output_dtype": enc["encode_output_dtype"] if enc is not None else None,
            "decode_observed": dec is not None,
            "decode_input_dtype": dec["decode_input_dtype"] if dec is not None else None,
            "decode_output_dtype": dec["decode_output_dtype"] if dec is not None else None,
            "intentional_fp32_ops": list(INTENTIONAL_FP32_VAE_OPS),
        }

    def _sync(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def enable_tiling(self) -> None:
        if hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()
        self.tiling_enabled = True

    def disable_tiling(self) -> None:
        if hasattr(self.vae, "disable_tiling"):
            self.vae.disable_tiling()
        self.tiling_enabled = False

    def _is_on_target_device(self) -> bool:
        if self.vae is None:
            return False
        for p in self.vae.parameters():
            return p.device == self.device
        for b in self.vae.buffers():
            return b.device == self.device
        return True

    def _ensure_on_device(self) -> float:
        if self._is_on_target_device():
            return 0.0
        t0 = time.perf_counter()
        # Move device ONLY without re-casting dtypes so any unexpected dtype drift remains observable
        self.vae.to(device=self.device)
        self._sync()
        return time.perf_counter() - t0

    def _maybe_offload(self) -> float:
        if self.config.residency != "offload_cpu":
            return 0.0
        t0 = time.perf_counter()
        self.vae.to(device="cpu")
        self._sync()
        return time.perf_counter() - t0

    def _latents_stats(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_dim = int(self.vae.config.z_dim)
        mu = ref.new_tensor(self.vae.config.latents_mean, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        sd = ref.new_tensor(self.vae.config.latents_std, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        return mu, sd

    @torch.inference_mode()
    def encode_video(self, video_pixels: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        """Encode `[B, 3, T, H, W]` video tensor into normalized FP32 Wan latents."""
        move_on_s = self._ensure_on_device()
        self._sync()
        t0 = time.perf_counter()
        mod_dtypes = self.inspect_module_dtypes()
        x = video_pixels.to(device=self.device, dtype=self.dtype)
        encode_in_dtype = x.dtype
        encoded = self.vae.encode(x)
        if hasattr(encoded, "latent_dist"):
            latents = encoded.latent_dist.mode()
        elif hasattr(encoded, "latents"):
            latents = encoded.latents
        else:
            latents = encoded[0] if isinstance(encoded, tuple) else encoded
        encode_out_dtype = latents.dtype
        self._last_encode_obs = {
            **mod_dtypes,
            "encode_input_dtype": str(encode_in_dtype),
            "encode_input_precision": dtype_to_precision_label(encode_in_dtype),
            "encode_output_dtype": str(encode_out_dtype),
            "encode_output_precision": dtype_to_precision_label(encode_out_dtype),
        }
        # Intentional FP32 normalization matching official Wan 2.2 pipeline
        latents_fp32 = latents.to(torch.float32)
        if not torch.isfinite(latents_fp32).all():
            raise ValueError(f"Non-finite VAE encode output (precision={self.config.precision})")
        mu, sd = self._latents_stats(latents_fp32)
        normed = (latents_fp32 - mu) / sd
        self._sync()
        encode_s = time.perf_counter() - t0
        move_off_s = self._maybe_offload()
        obs_summary = self.observed_precision_summary()
        return normed, {
            "vae_precision_requested": self.config.precision,
            "vae_precision": obs_summary["effective_execution_precision"],
            "vae_precision_observation": obs_summary,
            "vae_tiling": self.tiling_enabled,
            "vae_encode_s": encode_s,
            "vae_transfer_s": move_on_s + move_off_s,
        }

    @torch.inference_mode()
    def decode_latents(
        self,
        latents: torch.Tensor,
        *,
        return_gpu_uint8: bool = False,
        return_gpu_float: bool = False,
        return_cpu_uint8: bool = True,
    ) -> tuple[np.ndarray | None, torch.Tensor | None, dict[str, Any]]:
        """Decode normalized FP32 latents `[1, 16, T_lat, H/8, W/8]` into RGB uint8.

        Handoff modes:
          - `return_gpu_uint8=True, return_cpu_uint8=False`: returns `(None, [T,3,H,W] uint8 on device, telemetry)`
            avoiding full-clip GPU->CPU copy and extra float32 GPU allocation.
          - `return_gpu_uint8=True, return_cpu_uint8=True`: returns both CPU `[T,H,W,3]` uint8 (for
            provenance hashing or `--audit-input`) and GPU `[T,3,H,W]` uint8.
          - `return_gpu_float=True` (legacy compat): returns float32 `[T,3,H,W]` derived from quantized uint8.
        """
        move_on_s = self._ensure_on_device()
        self._sync()
        t0 = time.perf_counter()
        mod_dtypes = self.inspect_module_dtypes()
        # Intentional FP32 denormalization matching official Wan 2.2 pipeline
        z_fp32 = latents.to(device=self.device, dtype=torch.float32)
        mu, sd = self._latents_stats(z_fp32)
        denorm = (z_fp32 * sd + mu).to(self.dtype)
        decode_in_dtype = denorm.dtype
        decoded = self.vae.decode(denorm, return_dict=False)[0]
        decode_out_dtype = decoded.dtype
        self._last_decode_obs = {
            **mod_dtypes,
            "decode_input_dtype": str(decode_in_dtype),
            "decode_input_precision": dtype_to_precision_label(decode_in_dtype),
            "decode_output_dtype": str(decode_out_dtype),
            "decode_output_precision": dtype_to_precision_label(decode_out_dtype),
        }
        if not torch.isfinite(decoded).all():
            raise ValueError(f"Non-finite VAE decode output (precision={self.config.precision})")

        # Intentional FP32 post-decode clamp, luma telemetry & uint8 rounding
        dec_fp32 = decoded[0].to(torch.float32)  # [3, T, H, W]
        clip_low_frac = float((dec_fp32 <= -1.0).float().mean().item())
        clip_high_frac = float((dec_fp32 >= 1.0).float().mean().item())

        rgb_01 = ((dec_fp32.clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 0, 2, 3).contiguous()  # [T, 3, H, W]
        weights = rgb_01.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
        frame_luma = (rgb_01 * weights).sum(dim=1).mean(dim=(1, 2))  # [T]
        luma_np = frame_luma.cpu().numpy()
        luma_span = float(np.ptp(luma_np)) if len(luma_np) else 0.0
        luma_max_step = float(np.max(np.abs(np.diff(luma_np)))) if len(luma_np) > 1 else 0.0
        rgb_means = rgb_01.mean(dim=(2, 3)).cpu().numpy()  # [T, 3]
        rgb_channel_span = [float(np.ptp(rgb_means[:, c])) for c in range(3)]

        # Quantize once to uint8 [T, 3, H, W] matching exact Priority 2 rounding
        rgb_u8_gpu = (rgb_01 * 255.0).round().byte()
        del dec_fp32, rgb_01

        rgb_uint8: np.ndarray | None = None
        if return_cpu_uint8:
            rgb_uint8 = rgb_u8_gpu.permute(0, 2, 3, 1).contiguous().cpu().numpy()

        gpu_handoff: torch.Tensor | None = None
        if return_gpu_uint8:
            gpu_handoff = rgb_u8_gpu
        elif return_gpu_float:
            gpu_handoff = rgb_u8_gpu.float().div_(255.0)
        else:
            del rgb_u8_gpu

        self._sync()
        decode_s = time.perf_counter() - t0
        move_off_s = self._maybe_offload()
        obs_summary = self.observed_precision_summary()

        telemetry = {
            "vae_precision_requested": self.config.precision,
            "vae_precision": obs_summary["effective_execution_precision"],
            "vae_precision_observation": obs_summary,
            "vae_tiling": self.tiling_enabled,
            "vae_decode_s": decode_s,
            "vae_transfer_s": move_on_s + move_off_s,
            "cpu_clip_copied": bool(return_cpu_uint8),
            "gpu_handoff_dtype": str(gpu_handoff.dtype) if gpu_handoff is not None else None,
            "clip_low_fraction": clip_low_frac,
            "clip_high_fraction": clip_high_frac,
            "luma_start": float(luma_np[0]) if len(luma_np) else 0.0,
            "luma_end": float(luma_np[-1]) if len(luma_np) else 0.0,
            "luma_span": luma_span,
            "luma_max_step": luma_max_step,
            "rgb_channel_mean_span": rgb_channel_span,
        }
        return rgb_uint8, gpu_handoff, telemetry

    def shutdown(self) -> None:
        if self.vae is not None:
            try:
                self.vae.to("cpu")
            except Exception:
                pass
            self.vae = None
