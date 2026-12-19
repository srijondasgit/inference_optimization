from .common import activation_note, component_result


def run(profiler, hardware, total_ms):
    stats = profiler.output_statistics("output_projection")
    finite = stats["finite_fraction"] if stats else None
    finding = (
        "logits finite"
        if finite == 1
        else "non-finite projection output"
        if finite is not None
        else "output projection not detected"
    )
    return component_result(
        "Output Projection",
        "output_projection",
        profiler,
        total_ms,
        finding,
        activation_note(stats),
        (
            "For a larger vocabulary, benchmark lower-precision weights or a "
            "quantized model if this projection is a measured hotspot. Reducing "
            "vocabulary size changes model behavior and is not recommended as a "
            "generic inference tweak."
        ),
    )
