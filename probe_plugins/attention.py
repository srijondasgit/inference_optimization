from .common import component_result


def run(profiler, hardware, total_ms):
    count = len(profiler.timings["attention"])
    return component_result(
        "Attention Layer",
        "attention",
        profiler,
        total_ms,
        f"{count} timed attention calls" if count else "Attention modules not detected",
        (
            f"Attention was profiled on {hardware['backend']}; the measured module "
            "time includes the model's attention implementation and hook overhead."
        ),
        (
            "For long prompts, reduce prefill sequence length or benchmark a "
            "checkpoint/runtime with supported scaled-dot-product attention. Keep "
            "the prompt unchanged when comparing runs."
        ),
    )
