def component_result(tool, category, profiler, total_ms, finding, details, recommendation):
    values = profiler.timings[category]
    median_ms = profiler.median_ms(category)
    category_ms = sum(values)
    share = category_ms * 100 / total_ms if total_ms > 0 and values else None
    return {
        "tool": tool,
        "latency_ms": median_ms,
        "share_percent": share,
        "calls": len(values),
        "finding": finding,
        "details": details,
        "recommendation": recommendation,
    }


def activation_note(stats):
    if stats is None:
        return "Activation statistics were unavailable."
    return (
        f"Observed output RMS {stats['rms']:.5g} across {stats['elements']:,} "
        f"elements; finite values: {stats['finite_fraction']:.1%}."
    )
