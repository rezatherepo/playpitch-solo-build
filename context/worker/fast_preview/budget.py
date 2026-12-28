"""Offline, zero-network, fail-closed GPU budget admission controller for future Phase 3B runs.

Safety invariants (Priority 3A.3 Phase 6):
  - Does NOT connect to the RunPod API, does NOT import `runpod`, and NEVER creates or
    starts any GPU pod. All time and rate inputs are explicit or injected for CPU testing.
  - Enforces a hard total GPU budget ceiling of USD 1.00 and a mandatory USD 0.15
    termination/export reserve (USD 0.85 maximum active work ceiling).
  - Fails CLOSED (denies admission and flags mandatory stop) whenever:
      * GPU hourly rate is missing, non-finite, or <= 0
      * Elapsed billing cannot be computed or clock moves backwards
      * Pod termination control is unavailable or unverified
      * Projected elapsed + stage cost + termination reserve exceeds the USD 1.00 ceiling
      * Active elapsed spend already reached or crossed the USD 0.85 reserve boundary
  - Explicitly accounts for each fresh container invocation's cold startup, model load,
    manifest verification, exact render count (e.g., Stage 1 = 1 render, Stage 2 with
    `--warm-runs 2` = 3 renders, Stage 3 = 1 BF16 render), idle overhead, artifact export,
    and pod teardown.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable


HARD_TOTAL_BUDGET_CEILING_USD = 1.00
MANDATORY_TERMINATION_RESERVE_USD = 0.15


@dataclass(frozen=True)
class BudgetPolicy:
    hard_ceiling_usd: float = HARD_TOTAL_BUDGET_CEILING_USD
    termination_reserve_usd: float = MANDATORY_TERMINATION_RESERVE_USD
    safety_margin_multiplier: float = 1.15  # 15% conservative buffer on stage runtime estimates

    def __post_init__(self) -> None:
        if not math.isfinite(self.hard_ceiling_usd) or self.hard_ceiling_usd <= 0.0:
            raise ValueError(f"hard_ceiling_usd must be finite and > 0, got {self.hard_ceiling_usd!r}")
        if self.hard_ceiling_usd > HARD_TOTAL_BUDGET_CEILING_USD + 1e-9:
            raise ValueError(
                f"hard_ceiling_usd ({self.hard_ceiling_usd}) exceeds authorized Phase 3B cap ({HARD_TOTAL_BUDGET_CEILING_USD:.2f})"
            )
        if not math.isfinite(self.termination_reserve_usd) or self.termination_reserve_usd < MANDATORY_TERMINATION_RESERVE_USD - 1e-9:
            raise ValueError(
                f"termination_reserve_usd ({self.termination_reserve_usd}) below mandatory minimum ({MANDATORY_TERMINATION_RESERVE_USD:.2f})"
            )
        if self.termination_reserve_usd >= self.hard_ceiling_usd:
            raise ValueError("termination_reserve_usd must be strictly less than hard_ceiling_usd")
        if not math.isfinite(self.safety_margin_multiplier) or self.safety_margin_multiplier < 1.0:
            raise ValueError("safety_margin_multiplier must be finite and >= 1.0")

    @property
    def active_work_budget_usd(self) -> float:
        return round(self.hard_ceiling_usd - self.termination_reserve_usd, 6)


@dataclass(frozen=True)
class StageCostEstimate:
    """Explicit time & render accounting for one future Phase 3B execution stage."""

    stage_id: str
    description: str
    render_count: int
    fresh_container_startup_s: float
    model_load_and_verify_s: float
    render_compute_total_s: float
    idle_and_export_s: float
    uses_gpu: bool = True

    def __post_init__(self) -> None:
        if self.render_count < 0:
            raise ValueError("render_count must be >= 0")
        for fld in ("fresh_container_startup_s", "model_load_and_verify_s", "render_compute_total_s", "idle_and_export_s"):
            v = getattr(self, fld)
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{fld} must be finite and >= 0, got {v!r}")

    @property
    def raw_duration_s(self) -> float:
        return (
            self.fresh_container_startup_s
            + self.model_load_and_verify_s
            + self.render_compute_total_s
            + self.idle_and_export_s
        )

    def conservative_duration_s(self, multiplier: float = 1.15) -> float:
        return self.raw_duration_s * multiplier

    def estimated_usd(self, hourly_rate_usd: float, *, multiplier: float = 1.15) -> float:
        if not self.uses_gpu:
            return 0.0
        return (self.conservative_duration_s(multiplier) / 3600.0) * hourly_rate_usd


@dataclass(frozen=True)
class BudgetAdmissionDecision:
    stage_id: str
    admitted: bool
    reason: str
    must_terminate_pod: bool
    elapsed_billed_s: float | None
    elapsed_billed_usd: float | None
    projected_stage_usd: float | None
    projected_total_with_reserve_usd: float | None
    hard_ceiling_usd: float
    termination_reserve_usd: float
    active_work_budget_usd: float
    render_count: int
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_p3b_default_stage_plan() -> list[StageCostEstimate]:
    """Return conservative Phase 3B stage estimates explicitly accounting for fresh-container cold starts & render counts.

    Render counts per fresh `docker run`:
      - Stage 0: 0 GPU renders (zero-GPU CPU host preflight & offline FP8 conversion -> USD 0.00 GPU)
      - Stage 1: 1 render (`--warm-runs 0 --audit-input --stop-on-invalid p4`)
      - Stage 2: 3 renders (`--warm-runs 2 --stop-on-invalid p4`: 1 cold `first_pass` + 2 warm repeats)
      - Stage 3: 1 BF16 render (`--warm-runs 0 --audit-input --stop-on-invalid p4`)
      - Stage 4A/4B/4C/4D (conditional): 1 render each, ONLY if justified & admitted under USD 0.85 active cap
    """
    return [
        StageCostEstimate(
            stage_id="stage_0_cpu_preflight_and_conversion",
            description="Zero-GPU CPU host: asset verification, staging receipt, offline FP8 conversion",
            render_count=0,
            fresh_container_startup_s=0.0,
            model_load_and_verify_s=0.0,
            render_compute_total_s=0.0,
            idle_and_export_s=0.0,
            uses_gpu=False,
        ),
        StageCostEstimate(
            stage_id="stage_1_single_p4_fp8_smoke",
            description="Fresh container: provenance check + prequantized load + 1 p4 native FP8 dual-resident render (--warm-runs 0 --audit-input)",
            render_count=1,
            fresh_container_startup_s=25.0,
            model_load_and_verify_s=95.0,
            render_compute_total_s=95.0,  # 1 cold-pass render + audit QA + diagnostics
            idle_and_export_s=30.0,
            uses_gpu=True,
        ),
        StageCostEstimate(
            stage_id="stage_2_warm_p4_fp8_repeats",
            description="Fresh container: provenance check + prequantized load + 3 p4 renders (--warm-runs 2: 1 first_pass + 2 warm repeats)",
            render_count=3,
            fresh_container_startup_s=25.0,
            model_load_and_verify_s=95.0,
            render_compute_total_s=210.0,  # 1 cold first_pass (~85s) + 2 warm repeats (~62.5s each)
            idle_and_export_s=30.0,
            uses_gpu=True,
        ),
        StageCostEstimate(
            stage_id="stage_3_same_host_bf16_control",
            description="Fresh container: BF16 sequential control load + 1 p4 render (--warm-runs 0 --audit-input)",
            render_count=1,
            fresh_container_startup_s=25.0,
            model_load_and_verify_s=130.0,
            render_compute_total_s=180.0,  # ~142s P2 baseline + audit overhead
            idle_and_export_s=35.0,
            uses_gpu=True,
        ),
        StageCostEstimate(
            stage_id="stage_4a_conditional_fp8_sequential",
            description="Conditional single-variable isolation: 1 p4 fp8_sequential render (--warm-runs 0)",
            render_count=1,
            fresh_container_startup_s=25.0,
            model_load_and_verify_s=95.0,
            render_compute_total_s=135.0,
            idle_and_export_s=25.0,
            uses_gpu=True,
        ),
    ]


class BudgetAdmissionController:
    """Fail-closed GPU spend admission controller with simulated clock & mocked-rate testability."""

    def __init__(
        self,
        *,
        policy: BudgetPolicy | None = None,
        hourly_rate_usd: float | None = None,
        clock: Callable[[], float] | None = None,
        pod_start_epoch: float | None = None,
        elapsed_billed_usd_fn: Callable[[], float | None] | None = None,
        terminate_pod_fn: Callable[[], dict[str, Any]] | None = None,
        termination_control_verified: bool = False,
    ) -> None:
        self.policy = policy or BudgetPolicy()
        self.hourly_rate_usd = hourly_rate_usd
        self.clock = clock
        self.pod_start_epoch = pod_start_epoch
        self.elapsed_billed_usd_fn = elapsed_billed_usd_fn
        self.terminate_pod_fn = terminate_pod_fn
        self.termination_control_verified = termination_control_verified is True
        self.high_water_usd = 0.0
        self._last_clock = self._last_bill = None
        self._fault = self._closed = None
        self.decisions: list[BudgetAdmissionDecision] = []
        self.termination_invocations: list[dict[str, Any]] = []

    def _compute_elapsed_billing(self):
        if self._fault:
            return None, None, self._fault
        try:
            elapsed, cost, err = self._sample()
            if not err and math.isfinite(cost) and math.isfinite(elapsed):
                self.high_water_usd = max(self.high_water_usd, cost)
                return elapsed, self.high_water_usd, None
            self._fault = err or "fail_closed:invalid_total"
        except Exception:
            self._fault = "fail_closed:malformed_signal"
        return None, None, self._fault

    def _sample(self) -> tuple[float | None, float | None, str | None]:
        """Return `(elapsed_s, elapsed_usd, error_reason)` failing closed on any missing/invalid signal."""
        if type(self.hourly_rate_usd) not in (int, float) or not math.isfinite(self.hourly_rate_usd) or self.hourly_rate_usd <= 0.0:
            return None, None, "fail_closed:missing_or_invalid_hourly_rate"

        clock_elapsed_s: float | None = None
        if self.clock is not None or self.pod_start_epoch is not None:
            try:
                now = self.clock()
                if type(now) not in (float, int) or type(self.pod_start_epoch) not in (float, int):
                    raise ValueError()
                if self._last_clock is not None and now < self._last_clock:
                    return None, None, "fail_closed:clock_rollback"
                self._last_clock = now
            except Exception as exc:
                return None, None, f"fail_closed:clock_unavailable({type(exc).__name__})"
            if not math.isfinite(now) or not math.isfinite(self.pod_start_epoch):
                return None, None, "fail_closed:non_finite_clock_timestamp"
            clock_elapsed_s = now - float(self.pod_start_epoch)
            if clock_elapsed_s < 0.0:
                return None, None, "fail_closed:negative_elapsed_clock"

        provider_usd: float | None = None
        if self.elapsed_billed_usd_fn is not None:
            try:
                raw_usd = self.elapsed_billed_usd_fn()
            except Exception as exc:
                return None, None, f"fail_closed:billing_probe_failed({type(exc).__name__})"
            if type(raw_usd) not in (int, float) or not math.isfinite(float(raw_usd)) or float(raw_usd) < 0.0:
                return None, None, "fail_closed:unavailable_or_invalid_elapsed_billing"
            if self._last_bill is not None and raw_usd < self._last_bill:
                return None, None, "fail_closed:billing_rollback"
            self._last_bill = provider_usd = float(raw_usd)

        if clock_elapsed_s is None and provider_usd is None:
            return None, None, "fail_closed:unavailable_elapsed_billing"

        clock_usd = (clock_elapsed_s / 3600.0) * self.hourly_rate_usd if clock_elapsed_s is not None else 0.0
        # Take conservative max when both wall clock and provider billing feed are available
        elapsed_usd = max(clock_usd, provider_usd) if provider_usd is not None else clock_usd
        elapsed_s = clock_elapsed_s if clock_elapsed_s is not None else (elapsed_usd / self.hourly_rate_usd) * 3600.0
        return elapsed_s, elapsed_usd, None

    def check_stage_admission(self, stage: StageCostEstimate) -> BudgetAdmissionDecision:
        """Fail-closed admission check prior to launching a GPU stage."""
        if not stage.uses_gpu:
            dec = BudgetAdmissionDecision(
                stage_id=stage.stage_id,
                admitted=True,
                reason="admitted_zero_gpu_stage",
                must_terminate_pod=False,
                elapsed_billed_s=0.0,
                elapsed_billed_usd=0.0,
                projected_stage_usd=0.0,
                projected_total_with_reserve_usd=self.policy.termination_reserve_usd,
                hard_ceiling_usd=self.policy.hard_ceiling_usd,
                termination_reserve_usd=self.policy.termination_reserve_usd,
                active_work_budget_usd=self.policy.active_work_budget_usd,
                render_count=stage.render_count,
                detail="Zero-GPU host stage consumes USD 0.00 GPU budget",
            )
            self.decisions.append(dec)
            return dec

        # 1. Fail closed if termination controls are unavailable/unverified
        if self._closed or self.termination_control_verified is not True or not callable(self.terminate_pod_fn):
            dec = BudgetAdmissionDecision(
                stage_id=stage.stage_id,
                admitted=False,
                reason="fail_closed:termination_control_unavailable",
                must_terminate_pod=True,
                elapsed_billed_s=None,
                elapsed_billed_usd=None,
                projected_stage_usd=None,
                projected_total_with_reserve_usd=None,
                hard_ceiling_usd=self.policy.hard_ceiling_usd,
                termination_reserve_usd=self.policy.termination_reserve_usd,
                active_work_budget_usd=self.policy.active_work_budget_usd,
                render_count=stage.render_count,
                detail="Cannot admit GPU work without verified pod termination control",
            )
            self.decisions.append(dec)
            return dec

        # 2. Fail closed if rate or elapsed billing is missing/invalid
        elapsed_s, elapsed_usd, err = self._compute_elapsed_billing()
        if err is not None or elapsed_s is None or elapsed_usd is None or self.hourly_rate_usd is None:
            dec = BudgetAdmissionDecision(
                stage_id=stage.stage_id,
                admitted=False,
                reason=err or "fail_closed:unavailable_elapsed_billing",
                must_terminate_pod=True,
                elapsed_billed_s=elapsed_s,
                elapsed_billed_usd=elapsed_usd,
                projected_stage_usd=None,
                projected_total_with_reserve_usd=None,
                hard_ceiling_usd=self.policy.hard_ceiling_usd,
                termination_reserve_usd=self.policy.termination_reserve_usd,
                active_work_budget_usd=self.policy.active_work_budget_usd,
                render_count=stage.render_count,
                detail="Cannot admit GPU work when hourly rate or elapsed billing is unavailable",
            )
            self.decisions.append(dec)
            return dec

        # 3. Check if already at or past termination reserve boundary
        if elapsed_usd >= self.policy.active_work_budget_usd - 1e-9:
            dec = BudgetAdmissionDecision(
                stage_id=stage.stage_id,
                admitted=False,
                reason="denied:termination_reserve_reached",
                must_terminate_pod=True,
                elapsed_billed_s=round(elapsed_s, 3),
                elapsed_billed_usd=round(elapsed_usd, 6),
                projected_stage_usd=round(
                    stage.estimated_usd(self.hourly_rate_usd, multiplier=self.policy.safety_margin_multiplier), 6
                ),
                projected_total_with_reserve_usd=round(elapsed_usd + self.policy.termination_reserve_usd, 6),
                hard_ceiling_usd=self.policy.hard_ceiling_usd,
                termination_reserve_usd=self.policy.termination_reserve_usd,
                active_work_budget_usd=self.policy.active_work_budget_usd,
                render_count=stage.render_count,
                detail="Elapsed spend reached active budget ceiling; preserve USD 0.15 reserve for export & termination",
            )
            self.decisions.append(dec)
            return dec

        # 4. Compute conservative projected stage cost + mandatory termination reserve
        proj_stage_usd = stage.estimated_usd(
            self.hourly_rate_usd, multiplier=self.policy.safety_margin_multiplier
        )
        proj_total_with_reserve = elapsed_usd + proj_stage_usd + self.policy.termination_reserve_usd

        if proj_total_with_reserve > self.policy.hard_ceiling_usd + 1e-9:
            dec = BudgetAdmissionDecision(
                stage_id=stage.stage_id,
                admitted=False,
                reason="denied:projected_spend_exceeds_hard_ceiling",
                must_terminate_pod=True,
                elapsed_billed_s=round(elapsed_s, 3),
                elapsed_billed_usd=round(elapsed_usd, 6),
                projected_stage_usd=round(proj_stage_usd, 6),
                projected_total_with_reserve_usd=round(proj_total_with_reserve, 6),
                hard_ceiling_usd=self.policy.hard_ceiling_usd,
                termination_reserve_usd=self.policy.termination_reserve_usd,
                active_work_budget_usd=self.policy.active_work_budget_usd,
                render_count=stage.render_count,
                detail=(
                    f"elapsed={elapsed_usd:.4f} + stage={proj_stage_usd:.4f} + reserve={self.policy.termination_reserve_usd:.2f} "
                    f"= {proj_total_with_reserve:.4f} > hard_ceiling={self.policy.hard_ceiling_usd:.2f}"
                ),
            )
            self.decisions.append(dec)
            return dec

        dec = BudgetAdmissionDecision(
            stage_id=stage.stage_id,
            admitted=True,
            reason="admitted_within_budget",
            must_terminate_pod=False,
            elapsed_billed_s=round(elapsed_s, 3),
            elapsed_billed_usd=round(elapsed_usd, 6),
            projected_stage_usd=round(proj_stage_usd, 6),
            projected_total_with_reserve_usd=round(proj_total_with_reserve, 6),
            hard_ceiling_usd=self.policy.hard_ceiling_usd,
            termination_reserve_usd=self.policy.termination_reserve_usd,
            active_work_budget_usd=self.policy.active_work_budget_usd,
            render_count=stage.render_count,
            detail=(
                f"Admitted {stage.render_count} render(s) ({stage.raw_duration_s:.0f}s raw / "
                f"{stage.conservative_duration_s(self.policy.safety_margin_multiplier):.0f}s conservative)"
            ),
        )
        self.decisions.append(dec)
        return dec

    def enforce_teardown(self, *, trigger_reason: str) -> dict[str, Any]:
        """Invoke the verified termination callback and record the termination ledger."""
        if self._closed is not None:
            return self._closed
        for attempt in range(1, 4):
            try:
                response = self.terminate_pod_fn() if callable(self.terminate_pod_fn) else None
                ok = (type(response) is dict and response.get("terminated") is True
                      and response.get("pod_status") == "TERMINATED")
            except Exception:
                ok = False
            rec = dict(trigger_reason=trigger_reason, attempt=attempt, terminated=ok,
                       escalation_required=not ok and attempt == 3)
            self.termination_invocations.append(rec)
            if ok:
                break
        self._closed = rec
        return rec
