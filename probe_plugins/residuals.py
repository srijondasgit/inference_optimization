def run(profiler, hardware, total_ms):
    stats = profiler.residual_statistics()
    if stats is None:
        return {
            "tool": "Residuals",
            "latency_ms": None,
            "share_percent": None,
            "calls": 0,
            "finding": "Transformer blocks not detected",
            "details": "No matching transformer block input/output pairs were found.",
            "recommendation": "Use a Hugging Face causal transformer with inspectable block outputs.",
        }
    ratio = stats["median_update_to_input_rms"]
    finding = (
        "finite block outputs"
        if stats["finite_fraction"] == 1
        else "non-finite block outputs detected"
    )
    ratio_text = f"{ratio:.3f}" if ratio is not None else "unavailable"
    return {
        "tool": "Residuals",
        "latency_ms": None,
        "share_percent": None,
        "calls": stats["blocks"],
        "finding": finding,
        "details": (
            f"Checked {stats['blocks']} transformer blocks. The median RMS of "
            f"(block output - block input) / block input was {ratio_text}; "
            f"minimum finite-value fraction was {stats['finite_fraction']:.1%}. "
            "This delta is a residual-path stability proxy, not an isolated "
            "measurement of the residual-add kernel."
        ),
        "recommendation": (
            "No residual-specific hardware knob is indicated by this smoke run. "
            "Preserve the checkpoint's residual/norm ordering; if experimenting "
            "with lower precision, compare output quality and finite-value rates."
        ),
    }
