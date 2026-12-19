from .common import component_result


def run(profiler, hardware, total_ms):
    timings = profiler.timings["ffn"]
    count = len(timings)
    measured_time = (
        f"{sum(timings):.3f} ms accumulated module time"
        if timings
        else "No FFN timing was captured"
    )
    return component_result(
        "FFN",
        "ffn",
        profiler,
        total_ms,
        f"{count} timed FFN calls" if count else "FFN modules not detected",
        (
            f"The feed-forward modules were measured over the full generation run "
            f"on {hardware['backend']}. {measured_time}."
        ),
        (
            "If this is dominant on CPU, benchmark an INT8 runtime/checkpoint that "
            "explicitly supports this model's projection layers and compare "
            "end-to-end tokens/s; do not assume generic Linear quantization covers "
            "GPT-2 Conv1D layers."
        ),
    )
