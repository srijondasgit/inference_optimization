# Small Plugins for Diagnosing Language-Model Inference

## An initial hardware-aware component study

**Status:** sample / exploratory study
**Version:** 0.1.0
**Authors:** to be completed before publication or deposit

## Abstract

This sample study explores whether small, component-specific diagnostic
plugins can help identify where to investigate inference optimization in a
pretrained language model. Five plugins inspect the feed-forward network
(FFN), attention layer, residual paths, normalization, and output projection.
They collect module timings or simple numerical-health signals and combine
them with runtime hardware detection in a Markdown report.

The pilot used `sshleifer/tiny-gpt2` for a short deterministic generation
workload. In this run the model executed on CPU, although Windows reported an
Intel Arc GPU: the installed PyTorch build exposed no CUDA device and
`torch-directml` was absent. Attention accounted for 49.4% of the summed
instrumented component time; all observed normalization and projection
activations and transformer block outputs were finite. A sixth plugin emitted
a model-shaped SystemVerilog controller sketch and estimated raw weight
storage. These outputs demonstrate a workflow for prioritizing experiments,
not that any component or hardware configuration is universally optimal. The
checkpoint, workload, runtime, and hook overhead make the results a smoke-test
baseline only; the generated RTL does not implement inference arithmetic.

## Study question

Can a set of small, independently understandable probes provide useful
evidence about inference behavior and suggest the next optimization experiment
without presenting an unverified tuning guess as a result?

## Rationale and design

Inference profiling commonly reports end-to-end latency, but an overall number
does not identify which model component merits investigation. This prototype
uses narrow plugins that share one instrumented forward pass:

| Plugin | Signal collected | What the signal can help prioritize | What it does not establish |
|---|---|---|---|
| FFN | Per-call module wall time | Whether feed-forward work is a candidate for a quantized or fused-kernel comparison | That quantization will be supported or improve end-to-end speed |
| Attention Layer | Per-call attention-module wall time | Whether attention merits investigation, especially under longer-context workloads | An isolated attention-kernel benchmark or a result for other sequence lengths |
| Residuals | Finite-value check and median RMS of `(block output - block input) / block input` | A coarse check for non-finite block outputs and unusually large block-level changes | Residual-add latency, the exact residual update, or a quality/stability guarantee |
| Normalization | Per-call module wall time; output RMS and finite-value fraction | Whether normalization merits a fused-kernel check and whether outputs are finite | A numerical-accuracy comparison or a reason to alter pretrained normalization settings |
| Output Projection | Per-call projection wall time; output RMS and finite-value fraction | Whether a large-vocabulary projection merits a lower-precision comparison | A logits-quality check or evidence that changing vocabulary/model settings is safe |
| Hardware Blueprint | Model dimensions, raw-weight storage estimates, generated SystemVerilog control sequence | An initial hardware block diagram and RTL starting point tailored to the checkpoint | A complete inference engine, synthesis result, timing closure, or performance advantage |

Plugins are intentionally small and return the same report-oriented result
fields. Timing shares are formed from summed instrumented module times. The
residual plugin reports no latency because the current forward-hook probe
observes a whole transformer block, not the residual-add operator in isolation.

## Method

### Model and workload

- Checkpoint: [`sshleifer/tiny-gpt2`](https://huggingface.co/sshleifer/tiny-gpt2)
- Prompt: “A language model uses attention, feed-forward layers, residual
  connections, normalization, and an output projection.”
- Batch size: 1
- Prompt length: 22 tokens
- Generation: four new tokens, deterministic (`do_sample=False`), KV cache
  enabled
- Measured repetitions: 2; one uninstrumented generation was run before
  profiling as a warm-up
- Measurement: Python wall clock around each `generate` call; component
  forward hooks recorded module wall time. Timings are not hardware-counter
  measurements.

### Runtime and hardware

| Item | Observed configuration |
|---|---|
| Operating system | Windows |
| Python | 3.12.10 |
| PyTorch | 2.15.0+cpu |
| Transformers | 5.27.1 |
| Processor | Intel Core Ultra 7 255H; PyTorch intra-op threads: 16 |
| System graphics | Intel Arc Pro 140T GPU reported by Windows |
| Selected inference device | CPU |
| GPU availability in this run | `torch.cuda.is_available()` was false; `torch-directml` was not installed |

The system GPU being present does not mean the selected PyTorch runtime could
use it. No GPU execution or CPU-versus-GPU comparison was performed.

### Procedure

The runner loads the tokenizer and causal language model, switches the model
to evaluation mode, performs one warm-up generation, registers hooks for
recognized component modules and transformer blocks, and times two additional
generation calls under `torch.inference_mode()`. It then summarizes timing,
finite-value fractions, output RMS values, hardware-backend availability, and
suggested follow-up experiments. A separate configuration-driven hardware
plugin emits `hardware_report.sv` for GPT-2; its controller orders embedding,
GPT-2 pre-normalization, attention, residual, FFN, final normalization, and
logits operations for the configured number of layers. One controller
invocation represents a single decode step; prompt prefill and KV-cache storage
are outside the emitted module. Other model types are not given this
architecture-specific template.

Reproduce the recorded short workload from the project root:

```powershell
python -m pip install -r requirements.txt
python llm_hardware_check.py --model sshleifer/tiny-gpt2 --runs 2 --max-new-tokens 4 --batch-size 1 --device cpu --output hardware_report.md
```

The first execution may download the model. The detailed human-readable output
is in [`../hardware_report.md`](../hardware_report.md), generated controller
sketch in [`../hardware_report.sv`](../hardware_report.sv), and compact data
snapshot in [`results.json`](./results.json). Repeated runs can vary with
software, hardware load, model revisions, and measurement overhead.

## Results

| Component | Median observed module time | Share of summed instrumented component time | Calls | Numerical observation |
|---|---:|---:|---:|---|
| FFN | 0.0512 ms | 26.0% | 16 | — |
| Attention Layer | 0.0926 ms | 49.4% | 16 | — |
| Residuals | Not measured | Not applicable | 2 blocks | 100% of observed block outputs finite; median normalized block delta 0.029 |
| Normalization | 0.0075 ms | 14.4% | 40 | Output RMS 0.99361; 100% finite |
| Output Projection | 0.0370 ms | 10.3% | 8 | Output RMS 0.028007; 100% finite |

End-to-end generation was reported as 0.005 seconds and 878.55 generated
tokens/second for this four-token, single-sequence run. The report rounds wall
time to milliseconds; these figures should not be interpreted as a stable
throughput benchmark. Component shares sum to approximately 100% after rounding.

### Hardware blueprint output

The `sshleifer/tiny-gpt2` configuration reported hidden size 2, two layers,
two attention heads (head width 1), FFN width 8, vocabulary size 50,257, and
maximum context 1,024. The loaded model has 102,714 unique parameters. Raw
parameter storage is approximately 0.392 MiB at FP32, 0.196 MiB at FP16, or
0.098 MiB at INT8, before quantization scales, activations, buffers, and memory
alignment. GPT-2 ties the embedding and output-projection weights, so the raw
unique parameter count does not count that shared tensor twice.

The emitted RTL is a back-pressure-aware FSM for one decode step that sequences
embedding, pre-attention normalization, QKV, causal attention, attention
residual, pre-FFN normalization, FFN up-projection, GELU, FFN down-projection,
FFN residual, final normalization, and logits. It reports configuration
dimensions as parameters but intentionally leaves all datapath operations
abstract. The file is a controller/interface sketch—not synthesizable proof of
model inference—and no RTL simulator or synthesis tool was available in this
run. Its weight-size estimates are arithmetic estimates, not measured memory
use.

## Interpretation

1. **Hardware path is the first follow-up.** The run was CPU-executed, not
   GPU-accelerated, even though Windows reported a GPU. A compatible runtime
   path must be installed/configured before comparing GPU and CPU performance.
   The tiny model may still favor CPU because accelerator launch overhead can
   dominate small workloads.
2. **Attention is the largest measured component in this run.** At 49.4% of
   summed component time, it is a candidate for a controlled attention
   implementation or context-length experiment. The observed share is not
   proof that attention is the bottleneck for a larger model or longer prompt.
3. **FFN is a secondary candidate.** Its 26.0% share motivates a benchmark of a
   supported quantized/fused implementation. This checkpoint includes GPT-2
   projection layers; a generic quantization path must be verified to support
   those layer types before drawing conclusions.
4. **No immediate numerical alarm appeared in sampled outputs.** The recorded
   activations and block outputs were finite. This is a basic health check,
   not a validation of generated-text quality or numerical equivalence.
5. **Do not tune pretrained hyperparameters from this run alone.** The
   checkpoint's normalization epsilon/order and model dimensions should be
   preserved. Batch size, prompt length, precision, and backend are experiment
   variables for follow-up measurements, not guaranteed improvements.

## Limitations

- The tiny checkpoint, one prompt, batch size one, and four generated tokens
  are not representative of a production workload.
- Only two measured repetitions were used; no confidence intervals or
  statistical significance are claimed.
- Component hooks and synchronization add overhead. Python wall-clock timing
  can be noisy, and module timings should not be treated as isolated kernel
  latencies.
- The residual metric compares block input/output and is only a coarse proxy.
- There was no GPU run, CPU/GPU comparison, power measurement, memory
  measurement, quantization experiment, or output-quality assessment.
- The generated SystemVerilog contains a control FSM only. It has no model
  weights, tensor datapath, tokenizer, numeric implementation, or RTL
  testbench; no simulation, synthesis, timing, area, power, or equivalence
  result is claimed.
- System GPU enumeration is platform-specific. On the observed Windows machine,
  the script reports installed adapters separately from the inference backend.
- The checkpoint identifier is recorded, but this initial package does not pin
  a model revision or include the model weights.

## Follow-up study plan

The next version should add plugins only where they expose a measurable
question, record more machine-readable run metadata, and evaluate one change
at a time:

1. Pin model revision, software versions, and prompt dataset; add representative
   prompt and generation lengths.
2. Run multiple repetitions with warm-up and report distributions, rather than
   a single rounded throughput figure.
3. Add a supported Intel GPU backend or another available accelerator backend,
   then compare it against CPU under identical model and workload settings.
4. Sweep batch size and context length separately; report both per-request
   latency and aggregate tokens/second.
5. Benchmark supported precision/quantization and attention implementations,
   pairing performance with output-quality checks.
6. Add explicit residual-operator instrumentation and memory/energy probes
   only when their measurement definitions and platform support are clear.
7. Implement and verify the hardware datapath modules behind the generated
   controller; run RTL simulation, synthesis, and software/RTL equivalence
   checks before estimating hardware performance.

## Conclusion

Small plugins can make a first-pass inference report more actionable by
separating component timing, basic numerical-health checks, and hardware
availability. In this pilot they highlighted attention as the largest
instrumented component, revealed that the GPU was not available to the active
PyTorch runtime, and generated a model-config-shaped RTL controller sketch.
The useful outcome is a shortlist of experiments and a hardware design
starting point—not a claim of optimality, a complete accelerator, or a
prescription to change model hyperparameters.

## References and resources

- Brown, T. B., et al. (2020). “Language Models are Few-Shot Learners.”
  [arXiv:2005.14165](https://arxiv.org/abs/2005.14165).
- [`sshleifer/tiny-gpt2` model repository](https://huggingface.co/sshleifer/tiny-gpt2).
- [Transformers generation API](https://huggingface.co/docs/transformers/main_classes/text_generation).
- [PyTorch `inference_mode`](https://pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html).

## Publication note

This is an initial, exploratory sample study. Complete the author information,
review repository/model terms, select a reuse license, and verify all metadata
before depositing or citing it as a published work.
