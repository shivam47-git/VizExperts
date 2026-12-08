"""Turn evidence into a presence decision with explicit abstention reasons."""

from .evidence import fuse


def decision(cues: dict[str, float | None], low_alignment: bool,
             config: dict) -> tuple[str, float, float, str | None, bool]:
    """Return status, fused score, confidence, reason, and uncertainty flag."""
    score = fuse(cues, config["weights"])
    reference = cues.get("reference")
    structure = cues.get("reference_structure")
    if low_alignment and config["low_alignment_abstain"]:
        return "NOT_VERIFIABLE", score, 0.0, "low_alignment_confidence", True
    if reference is not None:
        if reference <= config["reference_absent_max"]:
            if structure is not None and structure <= config["reference_structure_absent_max"]:
                return "ABSENT", score, 1 - structure, "reference_structure_lost", False
            if structure is not None and structure >= config["reference_structure_present_min"]:
                return "PRESENT", score, structure, "reference_changed_structure_retained", False
            return "NOT_VERIFIABLE", score, 0.0, "reference_change_uncertain", True
        if reference >= config["reference_present_min"]:
            return "PRESENT", score, reference, "reference_unchanged", False
    if all(cues.get(key) is None for key in ("texture", "color")) and reference is None:
        return "NOT_VERIFIABLE", score, 0.0, "insufficient_local_context", True
    if score >= config["high"]:
        confidence = 0.5 + 0.5 * (score - config["high"]) / max(1e-6, 1 - config["high"])
        return "PRESENT", score, confidence, None, False
    if score <= config["low"]:
        confidence = 0.5 + 0.5 * (config["low"] - score) / max(1e-6, config["low"])
        return "ABSENT", score, confidence, None, False
    return "NOT_VERIFIABLE", score, 0.0, "ambiguous_evidence", True
