"""Decision rules for v1.8. An oracle pass is never a native-memory pass."""

from __future__ import annotations

from preregistered import (
    CAUSAL_FRACTION,
    CAUSAL_MIN_SCORED,
    CAUSAL_R_MIN,
    INTACT_COMPETENCE,
    LANGUAGE_NATS,
    RANDOM_R_MAX,
    RESTRICTED_GATE,
    RETENTION,
    UNRESTRICTED_GATE,
    WRONG_HISTORY_TRUE_MAX,
    ZERO_MATCH_MAX,
    site_role,
)


def _rate(flags):
    if not flags:
        return None
    return sum(bool(x) for x in flags) / len(flags)


def causal_site(records, site):
    """records are position-matched single-fact patch trials for one site.

    Each record has denom_ok, R, donor_match, random_R, random_donor_match,
    same_history_changed, zero_donor_match, wrong_history_true_match, aligned.
    """
    role = site_role(site)
    aligned = [r for r in records if r["aligned"]]
    scored = [r for r in aligned if r["denom_ok"] and r["R"] is not None]
    report = {
        "site": site,
        "role": role,
        "n_aligned": len(aligned),
        "n_scored": len(scored),
        "restoration": [r["R"] for r in scored],
        "memory_site": False,
        "status": "BLOCKED",
    }
    if len(scored) < CAUSAL_MIN_SCORED:
        report["reason"] = "too_few_positive_denominators"
        return report
    fraction = _rate([r["R"] >= CAUSAL_R_MIN for r in scored])
    donor = _rate([r["donor_match"] for r in scored])
    random_r = sum(r["random_R"] for r in scored) / len(scored)
    random_donor = _rate([r["random_donor_match"] for r in scored])
    same = _rate([r["same_history_changed"] for r in scored])
    zero = _rate([r["zero_donor_match"] for r in scored])
    wrong = _rate([r["wrong_history_true_match"] for r in scored])
    report.update(
        fraction=fraction,
        donor_match=donor,
        random_mean_R=random_r,
        random_donor_match=random_donor,
        same_history_change=same,
        zero_donor_match=zero,
        wrong_history_true_match=wrong,
    )
    if same != 0:
        report["status"] = "INVALID_PATCH"
        report["reason"] = "same_history_patch_changed_the_answer"
        return report
    passed = (
        fraction + 1e-12 >= CAUSAL_FRACTION
        and donor + 1e-12 >= CAUSAL_FRACTION
        and random_r < RANDOM_R_MAX
        and random_donor < donor
        and zero <= ZERO_MATCH_MAX
        and wrong <= WRONG_HISTORY_TRUE_MAX
    )
    report["effect"] = "PASS" if passed else "FAIL"
    if role != "qualifying":
        report["status"] = "ORACLE_ONLY" if passed else "FAIL"
        report["reason"] = "oracle_controls_do_not_license_a_bridge"
        report["memory_site"] = False
        return report
    report["status"] = "PASS" if passed else "FAIL"
    report["memory_site"] = passed
    return report


def native_memory_gate(restricted, unrestricted, intact, margin_lower, swapped_lower, zero_lower):
    """Packet recall gate. intact is the untouched-Qwen competence flag for this tier."""
    if intact is None or intact + 1e-12 < INTACT_COMPETENCE:
        return "BLOCKED", "intact_competence"
    if restricted is None or restricted + 1e-12 < RESTRICTED_GATE:
        return "FAIL", "restricted"
    if unrestricted is None or unrestricted + 1e-12 < UNRESTRICTED_GATE:
        return "FAIL", "unrestricted"
    if margin_lower is None or not margin_lower > 0:
        return "FAIL", "margin"
    if swapped_lower is None or not swapped_lower > 0:
        return "FAIL", "swapped"
    if zero_lower is None or not zero_lower > 0:
        return "FAIL", "zero"
    return "PASS", "native"


def retention_gate(delayed, immediate):
    if immediate is None or immediate <= 0 or delayed is None:
        return "BLOCKED"
    # Same inequality as v1.7: delayed - 0.8 * immediate, with a 1e-12 tolerance.
    return "PASS" if delayed - RETENTION * immediate >= -1e-12 else "FAIL"


def language_gate(excess_mean):
    if excess_mean is None:
        return "BLOCKED"
    return "PASS" if excess_mean <= LANGUAGE_NATS else "FAIL"


def with_language(native_status, native_reason, language_status):
    """The required native and language gates must both pass."""
    if native_status != "PASS":
        return native_status, native_reason
    if language_status != "PASS":
        return language_status, "language"
    return native_status, native_reason


def campaign_decision(intact_single, wiring_ok, site_reports, bridge_gate):
    """The narrowest unresolved failure, in the order the protocol runs."""
    if intact_single is None:
        return {"status": "BLOCKED", "failure": "intact_single_fact_not_run"}
    if intact_single + 1e-12 < INTACT_COMPETENCE:
        return {"status": "HOLD", "failure": "intact_single_fact_below_80"}
    if not wiring_ok:
        return {"status": "HOLD", "failure": "final_norm_wiring"}
    memory = [r for r in site_reports if r.get("memory_site")]
    if not memory:
        failures = [r for r in site_reports if r.get("role") == "qualifying"]
        return {
            "status": "HOLD",
            "failure": "no_qualifying_causal_site",
            "sites": [r.get("site") for r in failures],
            "bridge": "not_run",
        }
    if bridge_gate != "PASS":
        return {
            "status": "HOLD",
            "failure": "bridge_development_gate",
            "bridge": bridge_gate,
            "sites": [r["site"] for r in memory],
        }
    return {"status": "SEAL", "failure": None, "sites": [r["site"] for r in memory]}
