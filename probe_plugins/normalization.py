from .common import activation_note, component_result


def run(profiler, hardware, total_ms):
    stats = profiler.output_statistics("normalization")
    finite = stats["finite_fraction"] if stats else None
    finding = (
        "normalization outputs finite"
        if finite == 1
        else "non-finite normalization output"
        if finite is not None
        else "normalization modules not detected"
    )
    return component_result(
        "Normalization",
        "normalization",
        profiler,
        total_ms,
        finding,
        activation_note(stats),
        (
            "Normalization is usually not tuned with model hyperparameters. If it "
            "takes a notable latency share, benchmark the runtime's fused "
            "normalization kernels; keep epsilon and normalization type from the "
            "pretrained checkpoint."
        ),
    )
