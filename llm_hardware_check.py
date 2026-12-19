import argparse
import importlib.util
import platform
import statistics
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe_plugins import PLUGINS
from probe_plugins.profiler import ComponentProfiler


DEFAULT_MODEL = "sshleifer/tiny-gpt2"
DEFAULT_PROMPT = (
    "A language model uses attention, feed-forward layers, residual connections, "
    "normalization, and an output projection."
)


def detect_hardware(device):
    details = {
        "device": str(device),
        "backend": "CUDA" if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
        "logical_cpu_count": __import__("os").cpu_count() or 1,
        "platform": platform.platform(),
        "system_gpus": [],
    }
    if device.type == "cuda":
        details["gpu_name"] = torch.cuda.get_device_name(device)
    if platform.system() == "Windows":
        try:
            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController | "
                    "Select-Object -ExpandProperty Name) -join ';'",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )
            details["system_gpus"] = [
                name.strip() for name in result.stdout.split(";") if name.strip()
            ]
        except (OSError, subprocess.SubprocessError):
            pass
    details["torch_directml_installed"] = (
        importlib.util.find_spec("torch_directml") is not None
    )
    return details


def make_report(
    model_id, prompt_tokens, generated_tokens, batch_size, elapsed, hardware, results
):
    throughput = generated_tokens / elapsed if elapsed > 0 else 0.0
    lines = [
        "# LLM Inference Hardware Health Check",
        "",
        f"- **Model:** `{model_id}`",
        f"- **Run:** batch {batch_size}; prompt {prompt_tokens} tokens/sequence; "
        f"generated {generated_tokens} tokens/batch",
        f"- **Device/backend:** `{hardware['device']}` / {hardware['backend']}",
        f"- **Generation time:** {elapsed:.3f} s ({throughput:.2f} generated tokens/s)",
        f"- **PyTorch:** {hardware['torch_version']} (intra-op threads: "
        f"{hardware['torch_threads']})",
        "",
        "## Hardware alignment",
    ]
    system_gpus = hardware["system_gpus"]
    if hardware["backend"] == "CPU" and system_gpus:
        lines.append(
            "- **GPU backend unavailable to this run:** system adapter(s) detected ("
            + ", ".join(system_gpus)
            + "), but this PyTorch runtime has no CUDA backend. The run used the CPU."
        )
        if hardware["torch_directml_installed"]:
            lines.append(
                "- `torch-directml` is installed, but this diagnostic intentionally "
                "uses the standard PyTorch CPU/CUDA device selection; DirectML is not "
                "currently selected."
            )
        else:
            lines.append(
                "- This runtime also has no `torch-directml` package, so the Intel "
                "adapter is not available to this run."
            )
    elif hardware["backend"] == "CPU":
        lines.append(
            "- **CPU-only run:** this PyTorch build exposes no CUDA device. GPU "
            "acceleration could not be evaluated."
        )
    else:
        lines.append(
            f"- **GPU backend active:** {hardware.get('gpu_name', hardware['backend'])}. "
            "This confirms device use, not that every kernel is optimally tuned."
        )
    lines.extend(
        [
            "- This is a tiny pretrained GPT-2 checkpoint; its small tensor sizes "
            "are useful for a smoke diagnostic but are not representative of a "
            "production model's throughput or memory pressure.",
            "",
            "## Component tools",
            "",
            "| Tool | Median module time | Share of instrumented time | Calls | Finding |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for result in results:
        timing = (
            f"{result['latency_ms']:.4f} ms"
            if result["latency_ms"] is not None
            else "not measured"
        )
        share = (
            f"{result['share_percent']:.1f}%"
            if result["share_percent"] is not None
            else "n/a"
        )
        lines.append(
            f"| {result['tool']} | {timing} | {share} | "
            f"{result['calls']} | {result['finding']} |"
        )
    lines.extend(["", "## Findings and tuning suggestions", ""])
    for result in results:
        lines.append(f"### {result['tool']}")
        lines.append(result["details"])
        lines.append(f"**Suggested tuning:** {result['recommendation']}")
        lines.append("")

    blueprint = next(
        (result for result in results if "systemverilog" in result), None
    )
    if blueprint is not None:
        dimensions = blueprint["dimensions"]
        lines.extend(
            [
                "## Custom hardware design test",
                "",
                "This test converts model configuration into an initial architecture "
                "brief and a generated SystemVerilog control-sequencer sketch. It "
                "does **not** implement neural-network arithmetic or demonstrate "
                "that custom silicon would outperform a CPU/GPU.",
                "",
                f"- **Generated RTL:** `{Path(blueprint['rtl_path']).name}`",
                f"- **Shape:** {dimensions['num_layers']} layers; hidden "
                f"{dimensions['hidden_size']}; {dimensions['num_heads']} heads "
                f"({dimensions['head_dim']} per head); FFN {dimensions['ffn_size']}; "
                f"vocabulary {dimensions['vocab_size']:,}; context "
                f"{dimensions['max_context']:,}.",
                f"- **Raw unique-weight storage estimate:** "
                f"{dimensions['fp32_weight_mib']:.3f} MiB FP32, "
                f"{dimensions['fp16_weight_mib']:.3f} MiB FP16, or "
                f"{dimensions['int8_weight_mib']:.3f} MiB INT8. These estimates "
                "exclude quantization scales, activations, buffers, ECC, and "
                "interfaces; tied embeddings are counted once.",
                "- **Suggested datapath blocks:** token/position embedding store; "
                "reused matrix-MAC unit for QKV, attention output, FFN, and logits; "
                "causal attention/softmax; residual and LayerNorm units; GELU; "
                "activation SRAM and a host/token interface. The model's large "
                "vocabulary relative to its tiny hidden width makes the output "
                "projection/embedding storage an important design consideration.",
                "",
                "The emitted RTL is a back-pressure-aware sequencing shell. It "
                "sequences one decode step and contains compile-time model "
                "dimensions and operation sequencing only; prompt prefill, KV "
                "cache, weight memories, tensor ports, numeric formats, and compute "
                "engines must be designed, synthesized, simulated, and validated "
                "against the software checkpoint before it can run inference.",
                "",
                "```systemverilog",
                blueprint["systemverilog"].rstrip(),
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## Workload settings worth sweeping",
            "",
            f"- **Batch size (current: {batch_size}):** compare 1, 2, 4, and 8 "
            "if memory permits. Larger batches can improve aggregate throughput "
            "but often increase per-request latency; this tiny model may not benefit.",
            f"- **Prompt length (current: {prompt_tokens} tokens/sequence):** "
            "attention and prefill work grow with prompt length. Truncate only if "
            "the application can accept the context change.",
            "- **Generation length:** `--max-new-tokens` controls the response cap, "
            "so reducing it lowers total work but also shortens the answer; it is "
            "not a per-token speed optimization.",
            "",
        ]
    )

    hottest = max(
        (r for r in results if r["latency_ms"] is not None),
        key=lambda r: r["share_percent"] or 0,
        default=None,
    )
    lines.extend(["## Overall assessment", ""])
    if hardware["backend"] == "CPU" and system_gpus:
        lines.append(
            "The run was **not GPU-accelerated**: it ran on CPU while a system GPU "
            "was detected but unavailable to this PyTorch build. Optimality is not "
            "established; enable a compatible GPU backend and compare end-to-end "
            "performance against CPU, since this tiny model may be faster on CPU "
            "due to GPU launch overhead."
        )
    elif hardware["backend"] == "CPU":
        lines.append(
            "The run used the available CPU backend. GPU optimality is unknown "
            "because no GPU backend was exposed."
        )
    else:
        lines.append(
            "A GPU backend was used. Component timings below identify where further "
            "kernel or workload tuning is most likely to matter."
        )
    if hottest:
        lines.append(
            f"The largest measured component was **{hottest['tool']}** "
            f"({hottest['share_percent']:.1f}% of instrumented component time). "
            "Treat shares as diagnostic estimates: hooks and synchronization add "
            "overhead, particularly on accelerators."
        )
    lines.append(
        "For a meaningful tuning comparison, rerun with the intended production "
        "checkpoint, prompt lengths, batch size, and generation length. Compare "
        "tokens/s and end-to-end latency; do not infer a production speedup from "
        "this tiny checkpoint."
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description="Profile LLM components and generate a hardware design sketch."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--output", default="hardware_report.md")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.runs < 1 or args.max_new_tokens < 1 or args.batch_size < 1:
        parser.error("--runs, --max-new-tokens, and --batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in this PyTorch build")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    hardware = detect_hardware(device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()
    encoded = tokenizer(args.prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device).repeat(args.batch_size, 1)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device).repeat(args.batch_size, 1)

    generation_args = {
        "input_ids": input_ids,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if attention_mask is not None:
        generation_args["attention_mask"] = attention_mask
    with torch.inference_mode():
        model.generate(**generation_args)
        profiler = ComponentProfiler(model, device)
        profiler.start()
        elapsed_runs = []
        generated_tokens = 0
        try:
            for _ in range(args.runs):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                output = model.generate(**generation_args)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed_runs.append(time.perf_counter() - start)
                generated_tokens += (
                    output.shape[0] * (output.shape[-1] - input_ids.shape[-1])
                )
        finally:
            profiler.stop()

    elapsed = statistics.median(elapsed_runs)
    total_component_ms = sum(
        sum(profiler.timings[category])
        for category in ("ffn", "attention", "normalization", "output_projection")
        if profiler.median_ms(category) is not None
    )
    results = [
        plugin.run(profiler, hardware, total_component_ms)
        for plugin in PLUGINS
    ]
    output_path = Path(args.output)
    rtl_path = output_path.with_suffix(".sv")
    blueprint = next(
        (result for result in results if "systemverilog" in result), None
    )
    if blueprint is not None:
        rtl_path.write_text(blueprint["systemverilog"], encoding="utf-8")
        blueprint["rtl_path"] = rtl_path
    report = make_report(
        args.model,
        input_ids.shape[-1],
        generated_tokens // args.runs,
        args.batch_size,
        elapsed,
        hardware,
        results,
    )
    output_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
