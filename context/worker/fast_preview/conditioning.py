"""Prompt embedding cache and Wan 2.2 temporal identity-conditioning tensor builders.

Tenant / Privacy Isolation:
  - `PromptEmbeddingCache` caches ONLY generic text embeddings keyed by immutable model
    revision, text-encoder hash, tokenizer hash, dtype, role (positive vs negative), and
    prompt SHA-256.
  - Creator reference portraits, encoded image latents, and face embeddings are NEVER stored
    in shared caches across jobs.

Wan 2.2 Temporal VAE Mask Semantics (verified against diffusers WanImageToVideoPipeline):
  - Source video length `num_frames` must satisfy `(num_frames - 1) % 4 == 0` (81 -> 21, 129 -> 33).
  - Temporal mask has shape `[B, 4, T_lat, H/8, W/8]`:
      * Latent frame 0 represents source frame 0 repeated 4x -> `[1, 1, 1, 1]`
      * Latent frames 1..T_lat-2 represent source frames `1..N-5` -> `[0, 0, 0, 0]`
      * Latent frame T_lat-1 represents source frames `N-4..N-1`:
          - opening_only:       `[0, 0, 0, 0]`
          - opening_and_ending: `[0, 0, 0, 1]`
  - Wan 2.2 was trained on binary `{0.0, 1.0}` masks; arbitrary fractional masks are rejected
    unless an explicit lab-only flag `allow_experimental_fractional_mask=True` is set.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import threading
import time
from typing import Any, Callable

import torch

from .profiles import ConditioningMode, FastPreviewProfile


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_tensor_bytes(tensor: torch.Tensor) -> str:
    arr = tensor.detach().to("cpu").contiguous()
    if arr.dtype == torch.bfloat16:
        raw = arr.view(torch.uint16).numpy().tobytes()
    else:
        raw = arr.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PromptCacheKey:
    model_revision: str
    text_encoder_digest: str
    tokenizer_digest: str
    max_sequence_length: int
    dtype: str
    role: str  # "positive" | "negative"
    prompt_sha256: str

    def as_key_str(self) -> str:
        return "|".join(
            [
                self.model_revision,
                self.text_encoder_digest,
                self.tokenizer_digest,
                str(self.max_sequence_length),
                self.dtype,
                self.role,
                self.prompt_sha256,
            ]
        )


class PromptEmbeddingCache:
    """Thread-safe bounded LRU cache for reusable static prompt embeddings on CPU memory.

    Guarantees:
      - Positive and negative prompts use distinct `role` keys.
      - Includes model revision and encoder/tokenizer digests so model updates invalidate cleanly.
      - Returns detached clones so callers cannot accidentally mutate cached embeddings.
      - Never caches private creator imagery or per-job visual latents.
    """

    def __init__(self, max_entries: int = 32) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def make_key(
        self,
        *,
        model_revision: str,
        text_encoder_digest: str,
        tokenizer_digest: str,
        max_sequence_length: int,
        dtype: torch.dtype,
        role: str,
        prompt: str,
    ) -> PromptCacheKey:
        if role not in ("positive", "negative"):
            raise ValueError(f"Invalid prompt role: {role!r}")
        return PromptCacheKey(
            model_revision=model_revision,
            text_encoder_digest=text_encoder_digest,
            tokenizer_digest=tokenizer_digest,
            max_sequence_length=max_sequence_length,
            dtype=str(dtype),
            role=role,
            prompt_sha256=sha256_text(prompt),
        )

    def get_or_encode(
        self,
        key: PromptCacheKey,
        encode_fn: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, bool, float]:
        """Return (cpu_embedding_clone, cache_hit, elapsed_s)."""
        k_str = key.as_key_str()
        t0 = time.perf_counter()
        with self._lock:
            cached = self._store.get(k_str)
            if cached is not None:
                self._store.move_to_end(k_str)
                self.hits += 1
                return cached.clone(), True, time.perf_counter() - t0

        # Encode outside the lock so independent cache keys don't deadlock, while keeping CPU copy
        embedding = encode_fn().detach().to(device="cpu").contiguous()
        if not torch.isfinite(embedding.float()).all():
            raise ValueError(f"Non-finite text embedding produced for role={key.role}")
        with self._lock:
            self._store[k_str] = embedding
            self._store.move_to_end(k_str)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
            self.misses += 1
            return embedding.clone(), False, time.perf_counter() - t0

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._store), "max_entries": self.max_entries, "hits": self.hits, "misses": self.misses}


def build_wan_temporal_mask(
    *,
    batch_size: int,
    num_frames: int,
    latent_height: int,
    latent_width: int,
    anchor_end: bool,
    temporal_scale: int = 4,
    terminal_weight: float = 1.0,
    allow_experimental_fractional_mask: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build exact Wan 2.2 `[B, 4, T_lat, H_lat, W_lat]` binary conditioning mask.

    Matches `WanImageToVideoPipeline.prepare_latents` bit-for-bit when `terminal_weight` is binary.
    Rejects non-binary fractional weights unless `allow_experimental_fractional_mask=True`.
    """
    if num_frames < 5 or (num_frames - 1) % temporal_scale != 0:
        raise ValueError(f"num_frames must satisfy 4k+1 >= 5, got {num_frames}")
    if anchor_end:
        if not allow_experimental_fractional_mask and terminal_weight not in (0.0, 1.0):
            raise ValueError(
                f"Fractional terminal mask weight {terminal_weight} is out-of-distribution for Wan 2.2 "
                "and rejected by default. Use binary {0.0, 1.0} or set allow_experimental_fractional_mask=True."
            )
        if not (0.0 <= terminal_weight <= 1.0):
            raise ValueError(f"terminal_weight must be within [0.0, 1.0], got {terminal_weight}")

    mask = torch.zeros((batch_size, 1, num_frames, latent_height, latent_width), dtype=dtype, device=device)
    mask[:, :, 0] = 1.0
    if anchor_end and terminal_weight > 0.0:
        mask[:, :, num_frames - 1] = float(terminal_weight)

    first_frame_mask = torch.repeat_interleave(mask[:, :, 0:1], dim=2, repeats=temporal_scale)
    stacked = torch.cat([first_frame_mask, mask[:, :, 1:]], dim=2)
    num_latent_frames = (num_frames - 1) // temporal_scale + 1
    reshaped = stacked.view(batch_size, num_latent_frames, temporal_scale, latent_height, latent_width)
    return reshaped.transpose(1, 2).contiguous()


def build_wan_video_condition_pixels(
    image_tensor: torch.Tensor,
    *,
    num_frames: int,
    anchor_end: bool,
) -> torch.Tensor:
    """Construct `[B, 3, num_frames, H, W]` normalized `[-1, 1]` conditioning pixel sequence.

    `image_tensor` has shape `[B, 3, H, W]`. Unconditioned intermediate frames are exact zeros.
    """
    if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
        raise ValueError(f"Expected image tensor [B, 3, H, W], got {tuple(image_tensor.shape)}")
    b, c, h, w = image_tensor.shape
    first = image_tensor.unsqueeze(2)
    if not anchor_end:
        zeros = image_tensor.new_zeros((b, c, num_frames - 1, h, w))
        return torch.cat([first, zeros], dim=2)
    zeros = image_tensor.new_zeros((b, c, num_frames - 2, h, w))
    return torch.cat([first, zeros, first], dim=2)


def sample_deterministic_noise(
    *,
    seed: int,
    height: int,
    width: int,
    num_frames: int,
    device: torch.device | str,
    latent_channels: int = 16,
    spatial_scale: int = 8,
    temporal_scale: int = 4,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, str]:
    """Generate deterministic initial Gaussian noise matching Priority 2's generator semantics."""
    if height % spatial_scale != 0 or width % spatial_scale != 0:
        raise ValueError(f"Dimensions ({width}x{height}) must be divisible by {spatial_scale}")
    if (num_frames - 1) % temporal_scale != 0:
        raise ValueError(f"num_frames ({num_frames}) must satisfy 4k+1")
    dev = torch.device(device)
    t_lat = (num_frames - 1) // temporal_scale + 1
    h_lat = height // spatial_scale
    w_lat = width // spatial_scale
    gen_device = dev.type if dev.type == "cuda" and torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=gen_device).manual_seed(int(seed))
    noise = torch.randn((1, latent_channels, t_lat, h_lat, w_lat), generator=gen, device=gen_device, dtype=dtype)
    if noise.device != dev:
        noise = noise.to(dev)
    return noise, sha256_tensor_bytes(noise)


@torch.inference_mode()
def prepare_identity_conditioning(
    *,
    image_tensor: torch.Tensor,
    encode_video_latents_fn: Callable[[torch.Tensor], torch.Tensor],
    profile: FastPreviewProfile,
    num_frames: int,
    seed: int,
    device: torch.device | str,
    allow_experimental_conditioning: bool = False,
) -> dict[str, Any]:
    """Prepare initial noise and per-step binary Wan 2.2 conditioning tensors for `profile`.

    - Never caches creator reference tensors globally.
    - Guarantees experimental conditioning profiles fail closed unless explicitly opted in.
    """
    if profile.experimental and not allow_experimental_conditioning:
        raise ValueError(
            f"Profile {profile.name!r} uses experimental conditioning ({profile.conditioning_mode.value}); "
            "pass allow_experimental_conditioning=True to opt in explicitly."
        )

    dev = torch.device(device)
    b, _, h, w = image_tensor.shape
    h_lat, w_lat = h // 8, w // 8
    noise, noise_sha = sample_deterministic_noise(
        seed=seed, height=h, width=w, num_frames=num_frames, device=dev, dtype=torch.float32
    )

    def _encode_variant(anchor_end: bool) -> torch.Tensor:
        video_pixels = build_wan_video_condition_pixels(
            image_tensor, num_frames=num_frames, anchor_end=anchor_end
        )
        lat_cond = encode_video_latents_fn(video_pixels).to(device=dev, dtype=torch.float32)
        mask = build_wan_temporal_mask(
            batch_size=b,
            num_frames=num_frames,
            latent_height=h_lat,
            latent_width=w_lat,
            anchor_end=anchor_end,
            dtype=torch.float32,
            device=dev,
        )
        cond = torch.cat([mask, lat_cond], dim=1)
        if not torch.isfinite(cond).all():
            raise ValueError(f"Non-finite conditioning tensor (anchor_end={anchor_end})")
        return cond

    if profile.conditioning_mode == ConditioningMode.OPENING_ONLY:
        cond_open = _encode_variant(anchor_end=False)
        return {
            "latents": noise,
            "initial_noise_sha256": noise_sha,
            "condition_fn": lambda _step, _part: (cond_open, "opening_only"),
            "encoded_variants": ["opening_only"],
            "mask_semantics": "binary_opening_only",
        }

    if profile.conditioning_mode == ConditioningMode.OPENING_AND_ENDING:
        cond_both = _encode_variant(anchor_end=True)
        return {
            "latents": noise,
            "initial_noise_sha256": noise_sha,
            "condition_fn": lambda _step, _part: (cond_both, "opening_and_ending"),
            "encoded_variants": ["opening_and_ending"],
            "mask_semantics": "binary_opening_and_ending",
        }

    if profile.conditioning_mode == ConditioningMode.STEP_SCHEDULED_BINARY:
        cond_open = _encode_variant(anchor_end=False)
        cond_both = _encode_variant(anchor_end=True)
        anchored_steps = set(profile.terminal_anchor_steps or ())

        def _scheduled(step_idx: int, _part: str) -> tuple[torch.Tensor, str]:
            if step_idx in anchored_steps:
                return cond_both, "opening_and_ending"
            return cond_open, "opening_only"

        return {
            "latents": noise,
            "initial_noise_sha256": noise_sha,
            "condition_fn": _scheduled,
            "encoded_variants": ["opening_only", "opening_and_ending"],
            "mask_semantics": f"experimental_binary_step_scheduled(anchored_steps={sorted(anchored_steps)})",
        }

    raise ValueError(f"Unsupported conditioning mode: {profile.conditioning_mode!r}")
