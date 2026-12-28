"""Generation profiles, prompt variants, and exact Wan 2.2 flow sigma scheduling.

Preserves Priority 2 `control` and `p4` profiles unchanged as benchmark controls,
while adding experimentally separable motion-balanced profiles.

Note: Prompt timing instructions are soft conditioning guidance; exact beat timing
is never guaranteed by the diffusion model.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import floor

# Exact Priority 2 prompts preserved verbatim for controlled A/B benchmarking.
P2_BASELINE_PROMPT = (
    "A live studio portrait of the same adult woman in the reference photo. "
    "Camera locked, steady soft light, unchanged gray backdrop and clothing. "
    "She meets the lens. She turns her head a little to her right and lifts her chin, "
    "blinks once in the middle and relaxes her shoulders, then gently turns back to the lens. "
    "Both eyes open, lips softly closed in a slight smile, still for the last half second. "
    "Realistic skin texture and natural breathing. Keep her features and hair consistent."
)

P2_BASELINE_NEGATIVE = (
    "exposure pumping, waxy skin, blurry, double lash lines, sliding irises, "
    "changing teeth, speaking, moving background, camera motion, duplicated hair, "
    "different person, face morphing, distorted features, static photograph"
)

# Curated prompt variants (timing is guidance only, never guaranteed).
PROMPT_VARIANTS: dict[str, str] = {
    "p2_baseline": P2_BASELINE_PROMPT,
    "gentle_movement": (
        "A candid live studio portrait of the same adult subject from the reference photo. "
        "Locked tripod camera, constant soft window light, unchanged backdrop and clothing. "
        "Subtle natural breathing, relaxed shoulders, a gentle slight head tilt, one natural blink, "
        "softly closed lips in a calm slight smile, returning smoothly to look into the lens with "
        "both eyes open in a steady final hold. Realistic skin texture, consistent hair and features."
    ),
    "motion_balanced": (
        "A natural live studio portrait of the same adult subject from the reference photo. "
        "Camera locked on a tripod, steady soft daylight, completely unchanged studio backdrop and clothing. "
        "Beginning with calm eye contact, she smoothly turns her head moderately to one side with a "
        "relaxed posture and natural breathing, blinks once naturally, softens her expression with a "
        "gentle closed-mouth smile, then turns smoothly back to face the lens squarely with both eyes "
        "open and settled for the closing beat. Realistic fine skin detail and consistent facial identity."
    ),
    "expressive_turn": (
        "A realistic live studio portrait of the same adult subject from the reference photo. "
        "Locked camera, steady exposure, unchanged plain backdrop and wardrobe. "
        "She starts facing the camera, turns her head naturally about thirty degrees to her right "
        "while relaxing her shoulders and breathing gently, blinks once with a relaxed expression, "
        "then smoothly turns back to face the lens directly with both eyes open, calm slight smile, "
        "and steady final hold. Natural skin texture, no camera drift, consistent features and hair."
    ),
}


class ConditioningMode(str, Enum):
    OPENING_ONLY = "opening_only"
    OPENING_AND_ENDING = "opening_and_ending"
    # Experimental: binary opening-only during high-noise steps, binary opening+ending during low-noise steps
    STEP_SCHEDULED_BINARY = "step_scheduled_binary"


@dataclass(frozen=True)
class FastPreviewProfile:
    name: str
    steps: int
    split: int
    shift: float
    cfg: float
    lightning: bool
    conditioning_mode: ConditioningMode
    prompt_variant: str = "p2_baseline"
    experimental: bool = False
    # For STEP_SCHEDULED_BINARY: step indices (0-based) that use binary opening+ending anchor
    terminal_anchor_steps: tuple[int, ...] | None = None
    description: str = ""

    @property
    def anchor_end(self) -> bool:
        return self.conditioning_mode != ConditioningMode.OPENING_ONLY


FAST_PREVIEW_PROFILES: dict[str, FastPreviewProfile] = {
    # Profile A — Exact Priority 2 opening-only benchmark control
    "control": FastPreviewProfile(
        name="control",
        steps=4,
        split=2,
        shift=8.0,
        cfg=1.0,
        lightning=True,
        conditioning_mode=ConditioningMode.OPENING_ONLY,
        prompt_variant="p2_baseline",
        experimental=False,
        description="Priority 2 opening-only 4-step LightX2V V1 benchmark control.",
    ),
    # Profile B — Exact Priority 2 opening-and-ending anchor benchmark control (UNCHANGED)
    "p4": FastPreviewProfile(
        name="p4",
        steps=4,
        split=2,
        shift=8.0,
        cfg=1.0,
        lightning=True,
        conditioning_mode=ConditioningMode.OPENING_AND_ENDING,
        prompt_variant="p2_baseline",
        experimental=False,
        description="Priority 2 stabilized 4-step LightX2V V1 opening+ending binary anchor (unchanged control).",
    ),
    # Profile C1 — Motion-balanced prompt control keeping exact in-distribution binary anchor
    "p4_motion_balanced": FastPreviewProfile(
        name="p4_motion_balanced",
        steps=4,
        split=2,
        shift=8.0,
        cfg=1.0,
        lightning=True,
        conditioning_mode=ConditioningMode.OPENING_AND_ENDING,
        prompt_variant="motion_balanced",
        experimental=False,
        description="Motion-balanced prompt variant with in-distribution binary opening+ending anchor.",
    ),
    # Profile C2 — Experimental binary step-scheduled terminal conditioning (flag-gated)
    "p4_motion_guided_exp": FastPreviewProfile(
        name="p4_motion_guided_exp",
        steps=4,
        split=2,
        shift=8.0,
        cfg=1.0,
        lightning=True,
        conditioning_mode=ConditioningMode.STEP_SCHEDULED_BINARY,
        prompt_variant="motion_balanced",
        experimental=True,
        terminal_anchor_steps=(2, 3),
        description=(
            "EXPERIMENTAL: Binary opening-only during high-noise steps (0,1) to preserve head-turn motion, "
            "switching to binary opening+ending anchor on low-noise steps (2,3) to lock identity and final gaze."
        ),
    ),
    # Higher-step non-Lightning controls preserved from Priority 2
    "m24": FastPreviewProfile(
        name="m24",
        steps=24,
        split=9,
        shift=5.0,
        cfg=3.5,
        lightning=False,
        conditioning_mode=ConditioningMode.OPENING_AND_ENDING,
        prompt_variant="p2_baseline",
        experimental=False,
        description="Priority 2 24-step non-Lightning reference profile.",
    ),
    "m40": FastPreviewProfile(
        name="m40",
        steps=40,
        split=15,
        shift=5.0,
        cfg=3.5,
        lightning=False,
        conditioning_mode=ConditioningMode.OPENING_AND_ENDING,
        prompt_variant="p2_baseline",
        experimental=False,
        description="Priority 2 40-step non-Lightning reference profile.",
    ),
}

# Supported native Wan 2.2 vertical 9:16 mod-16 diffusion rasters
SUPPORTED_SIZES: dict[int, int] = {
    480: 848,
    576: 1024,
    720: 1280,
}

# Supported 16 fps Wan 4k+1 source frame counts (5.0s -> 81 -> 120@24fps, 8.0s -> 129 -> 192@24fps)
SUPPORTED_FRAMES: tuple[int, ...] = (81, 129)

DEFAULT_SEED = 424242
DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 848
DEFAULT_FRAMES = 81
DEFAULT_SOURCE_FPS = 16
DEFAULT_DELIVERY_FPS = 24
DEFAULT_LORA_STRENGTH = 1.0


def build_sigma_schedule(profile: FastPreviewProfile) -> list[float]:
    """Exact 1000-bin simple flow-matching Euler schedule ending at 0.0 (matching Priority 2)."""
    if profile.steps <= 0 or not (0 < profile.split < profile.steps):
        raise ValueError(f"Invalid step/split configuration: steps={profile.steps}, split={profile.split}")
    alphas = [1.0 - floor(i * 1000 / profile.steps) / 1000.0 for i in range(profile.steps)]
    sigmas = [profile.shift * x / (1.0 + (profile.shift - 1.0) * x) for x in alphas] + [0.0]
    if not profile.lightning and sum(s >= 0.9 for s in sigmas) != profile.split:
        raise ValueError(
            f"Unexpected non-Lightning expert switch: split={profile.split}, "
            f"sigmas>=0.9 count={sum(s >= 0.9 for s in sigmas)}"
        )
    return sigmas


def resolve_prompt(profile: FastPreviewProfile, custom_prompt: str | None = None, prompt_variant: str | None = None) -> str:
    if custom_prompt is not None and custom_prompt.strip():
        return custom_prompt.strip()
    variant_key = prompt_variant or profile.prompt_variant
    if variant_key not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt_variant {variant_key!r}; expected one of {sorted(PROMPT_VARIANTS)}")
    return PROMPT_VARIANTS[variant_key]
