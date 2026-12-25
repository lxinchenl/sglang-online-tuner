"""Deb decisions for window scores with a symmetric fixed first-token horizon."""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from statistics import NormalDist

ALPHA = {"token": 0.01, "ttft": 0.05, "ret": 0.02}
ACCEPT = {"repair", "gain", "non_degraded", "severity_gain"}


def set_token_alpha(value: float) -> float:
    """Update the ITL/token guard breach threshold in place (default 0.01 = 1%)."""
    val = float(value)
    if not (0.0 < val < 1.0):
        raise ValueError(f"token_alpha must be in (0, 1), got {value!r}")
    ALPHA["token"] = val
    return val


def lower(k, n, delta=0.01):
    if not n:
        raise ValueError("empty exposure")
    p = k / n
    if not k or not delta:
        return p
    z = NormalDist().inv_cdf(1 - delta)
    return (p + z * z / (2 * n) - z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / (
        1 + z * z / n
    )


@dataclass
class Score:
    counts: dict
    j: float
    pending: int = 0
    joint_slo: float | None = None

    def flags(self, delta=0.01):
        return {m for m, (k, n) in self.counts.items() if lower(k, n, delta) > ALPHA[m]}

    def severity(self, metrics=None):
        """Pure guard-count excess severity (no hardcoded absolute J2 cutoff)."""
        keys = self.counts.keys() if metrics is None else metrics
        errors = {
            m: max(0.0, self.counts[m][0] / self.counts[m][1] / ALPHA[m] - 1.0)
            for m in keys
            if m in self.counts and self.counts[m][1]
        }
        return hypot(1.0, *errors.values())


def j2_regressed(old, new, j_tol=1.25, j_abs_tol=0.20):
    """Return True if J2 regressed beyond the relative/absolute amplitude ceiling."""
    if not isfinite(new.j):
        return True
    if not isfinite(old.j):
        return False
    ceiling = max(j_tol * old.j, old.j + j_abs_tol)
    return new.j > ceiling


def joint_slo_regressed(old, new, max_drop=0.04):
    """Return True if request-level Joint SLO (TTFT<=2 & TPOT<=slo_ms) dropped materially."""
    if old.joint_slo is None or new.joint_slo is None:
        return False
    return new.joint_slo < old.joint_slo - max_drop


def has_severity_gain(
    old,
    new,
    was,
    *,
    repair_j_tol=1.25,
    repair_j_abs_tol=0.20,
    joint_max_drop=0.04,
    old_retract=None,
    new_retract=None,
    old_tpot=None,
    new_tpot=None,
    old_itl_p99=None,
    new_itl_p99=None,
    slo_ms=None,
):
    """Check >=20% breach mitigation using relative J2/ITL change amplitude or active retract-storm relief."""
    if j2_regressed(old, new, j_tol=repair_j_tol, j_abs_tol=repair_j_abs_tol):
        return False
    if joint_slo_regressed(old, new, max_drop=joint_max_drop):
        return False
    u_old = old.severity()
    u_new = new.severity()
    if isfinite(u_old) and isfinite(u_new) and u_new <= 0.8 * u_old:
        return True
    if "ttft" in was and isfinite(old.j) and isfinite(new.j) and old.j > 0 and new.j <= 0.8 * old.j:
        non_ttft = [m for m in ALPHA if m != "ttft"]
        u_nt_old = old.severity(non_ttft)
        u_nt_new = new.severity(non_ttft)
        if isfinite(u_nt_old) and isfinite(u_nt_new) and u_nt_new <= 1.05 * u_nt_old:
            return True
    if (
        "token" in was
        and old_itl_p99 is not None
        and new_itl_p99 is not None
        and slo_ms is not None
        and old_itl_p99 > 1.5 * slo_ms
        and new_itl_p99 <= 0.75 * old_itl_p99
    ):
        non_token = [m for m in ALPHA if m != "token"]
        u_nt_old = old.severity(non_token)
        u_nt_new = new.severity(non_token)
        if isfinite(u_nt_old) and isfinite(u_nt_new) and u_nt_new <= 1.05 * u_nt_old:
            return True
    if (
        old_retract is not None
        and new_retract is not None
        and old_retract >= 3
        and new_retract <= 0.25 * old_retract
        and (
            old_tpot is None
            or new_tpot is None
            or (old_tpot > 0 and new_tpot <= 0.90 * old_tpot)
        )
    ):
        return True
    return False


def decide(
    old,
    new,
    delta=0.01,
    margin=0.1,
    *,
    non_degradation=False,
    allow_non_degradation=True,
    j_tol=1.10,
    j_abs_tol=0.05,
    repair_j_tol=1.25,
    repair_j_abs_tol=0.20,
    joint_max_drop=0.04,
    old_retract=None,
    new_retract=None,
    old_tpot=None,
    new_tpot=None,
    old_itl_p99=None,
    new_itl_p99=None,
    slo_ms=None,
):
    if not all(n for s in (old, new) for _, n in s.counts.values()):
        return "inconclusive"
    was, now = old.flags(delta), new.flags(delta)
    if was and not now:
        for m in was:
            k, n = new.counts[m]
            ko, no = old.counts[m]
            if k / n > ALPHA[m] and k / n > 0.8 * ko / no:
                return "insufficient_repair"
        if j2_regressed(old, new, j_tol=repair_j_tol, j_abs_tol=repair_j_abs_tol):
            return "j2_regression"
        if joint_slo_regressed(old, new, max_drop=joint_max_drop):
            return "joint_slo_regression"
        return "repair"
    if now and not was:
        return "new_breach"
    if not was:
        if non_degradation and allow_non_degradation:
            if not isfinite(new.j):
                return "degraded"
            if joint_slo_regressed(old, new, max_drop=joint_max_drop):
                return "joint_slo_regression"
            if new.j <= (1 - margin) * old.j:
                return "gain"
            ceiling = max(j_tol * old.j, old.j + j_abs_tol)
            return "non_degraded" if new.j <= ceiling else "degraded"
        if joint_slo_regressed(old, new, max_drop=joint_max_drop):
            return "joint_slo_regression"
        return "gain" if isfinite(new.j) and new.j <= (1 - margin) * old.j else "keep"
    if now - was:
        return "new_breach"
    return (
        "severity_gain"
        if has_severity_gain(
            old,
            new,
            was,
            repair_j_tol=repair_j_tol,
            repair_j_abs_tol=repair_j_abs_tol,
            joint_max_drop=joint_max_drop,
            old_retract=old_retract,
            new_retract=new_retract,
            old_tpot=old_tpot,
            new_tpot=new_tpot,
            old_itl_p99=old_itl_p99,
            new_itl_p99=new_itl_p99,
            slo_ms=slo_ms,
        )
        else "still_breached"
    )
