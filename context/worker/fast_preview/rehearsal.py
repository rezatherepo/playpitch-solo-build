"""Offline model only. No subprocesses, cloud clients, or live execution path."""
from .budget import BudgetAdmissionController, StageCostEstimate, build_p3b_default_stage_plan


def rehearse(controller: BudgetAdmissionController, poll, *, independent_stop=False):
    # poll(stage, seconds) supplies simulated one-second events, never runs a job.
    boot = StageCostEstimate("boot", "boot and pull", 0, 180, 0, 0, 0)
    plan = [boot, *build_p3b_default_stage_plan()[1:4]]
    ledger = {"simulation": True, "gpu_spend_usd": 0, "completed": []}
    reason = "invalid_control"
    try:
        if (independent_stop is not True or not callable(controller.clock)
                or controller.pod_start_epoch is None or not callable(controller.elapsed_billed_usd_fn)):
            return ledger
        for stage in plan:
            gate = controller.check_stage_admission(stage)
            reason = gate.reason
            if not gate.admitted:
                return ledger
            start = controller._last_clock
            limit = stage.conservative_duration_s(controller.policy.safety_margin_multiplier)
            for tick in range(1, int(limit) + 2):
                last = controller._last_clock
                state = poll(stage, tick)
                _, cost, error = controller._compute_elapsed_billing()
                if error:
                    reason = error
                    return ledger
                if controller._last_clock <= last or controller._last_clock - start > limit:
                    reason = "timeout_or_stalled_clock"
                    return ledger
                if cost + controller.hourly_rate_usd / 3600 >= controller.policy.active_work_budget_usd:
                    reason = "reserve_guard"
                    return ledger
                if state == "PASS":
                    ledger["completed"].append(stage.stage_id)
                    break
                if state != "RUNNING":
                    reason = "stage_failed_or_QA_HOLD"
                    return ledger
            else:
                reason = "timeout"
                return ledger
        reason = "complete"
    except Exception:
        reason = "stage_exception"
    finally:
        stop = controller.enforce_teardown(trigger_reason=reason)
        _, cost, err = controller._compute_elapsed_billing()
        ledger.update(reason=reason, decisions=[x.to_dict() for x in controller.decisions],
                      termination_attempts=controller.termination_invocations,
                      simulated_peak_usd=controller.high_water_usd, billing_error=err,
                      verified_complete=(reason == "complete" and stop["terminated"] and not err
                                         and cost <= controller.policy.hard_ceiling_usd))
    return ledger
