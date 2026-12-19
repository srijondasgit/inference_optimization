# LLM Inference Hardware Health Check

- **Model:** `sshleifer/tiny-gpt2`
- **Run:** batch 1; prompt 22 tokens/sequence; generated 4 tokens/batch
- **Device/backend:** `cpu` / CPU
- **Generation time:** 0.005 s (878.55 generated tokens/s)
- **PyTorch:** 2.15.0+cpu (intra-op threads: 16)

## Hardware alignment
- **GPU backend unavailable to this run:** system adapter(s) detected (Intel(R) Arc(TM) Pro 140T GPU (32GB)), but this PyTorch runtime has no CUDA backend. The run used the CPU.
- This runtime also has no `torch-directml` package, so the Intel adapter is not available to this run.
- This is a tiny pretrained GPT-2 checkpoint; its small tensor sizes are useful for a smoke diagnostic but are not representative of a production model's throughput or memory pressure.

## Component tools

| Tool | Median module time | Share of instrumented time | Calls | Finding |
|---|---:|---:|---:|---|
| FFN | 0.0512 ms | 26.0% | 16 | 16 timed FFN calls |
| Attention Layer | 0.0926 ms | 49.4% | 16 | 16 timed attention calls |
| Residuals | not measured | n/a | 2 | finite block outputs |
| Normalization | 0.0075 ms | 14.4% | 40 | normalization outputs finite |
| Output Projection | 0.0370 ms | 10.3% | 8 | logits finite |
| Hardware Blueprint | not measured | n/a | n/a | generated a model-config-specific RTL control sketch |

## Findings and tuning suggestions

### FFN
The feed-forward modules were measured over the full generation run on CPU. 0.851 ms accumulated module time.
**Suggested tuning:** If this is dominant on CPU, benchmark an INT8 runtime/checkpoint that explicitly supports this model's projection layers and compare end-to-end tokens/s; do not assume generic Linear quantization covers GPT-2 Conv1D layers.

### Attention Layer
Attention was profiled on CPU; the measured module time includes the model's attention implementation and hook overhead.
**Suggested tuning:** For long prompts, reduce prefill sequence length or benchmark a checkpoint/runtime with supported scaled-dot-product attention. Keep the prompt unchanged when comparing runs.

### Residuals
Checked 2 transformer blocks. The median RMS of (block output - block input) / block input was 0.029; minimum finite-value fraction was 100.0%. This delta is a residual-path stability proxy, not an isolated measurement of the residual-add kernel.
**Suggested tuning:** No residual-specific hardware knob is indicated by this smoke run. Preserve the checkpoint's residual/norm ordering; if experimenting with lower precision, compare output quality and finite-value rates.

### Normalization
Observed output RMS 0.99361 across 10 elements; finite values: 100.0%.
**Suggested tuning:** Normalization is usually not tuned with model hyperparameters. If it takes a notable latency share, benchmark the runtime's fused normalization kernels; keep epsilon and normalization type from the pretrained checkpoint.

### Output Projection
Observed output RMS 0.028007 across 50,257 elements; finite values: 100.0%.
**Suggested tuning:** For a larger vocabulary, benchmark lower-precision weights or a quantized model if this projection is a measured hotspot. Reducing vocabulary size changes model behavior and is not recommended as a generic inference tweak.

### Hardware Blueprint
Derived hidden size 2, 2 layers, 2 heads (head width 1), FFN width 8, vocabulary 50,257, and context limit 1,024. The model has 102,714 unique parameters; raw weights alone are approximately 0.392 MiB at FP32, 0.196 MiB at FP16, or 0.098 MiB at INT8, excluding scales, activations, buffers, and control logic.
**Suggested tuning:** Treat the generated SystemVerilog as a controller/interface sketch, not a complete inference engine. Add and verify weight/activation memories, MAC datapaths, causal masking/softmax, GELU, normalization, residual arithmetic, tokenizer/host interface, and output sampling. Choose precision, throughput, latency, memory bandwidth, and power targets before selecting array size or SRAM capacity.

## Custom hardware design test

This test converts model configuration into an initial architecture brief and a generated SystemVerilog control-sequencer sketch. It does **not** implement neural-network arithmetic or demonstrate that custom silicon would outperform a CPU/GPU.

- **Generated RTL:** `hardware_report.sv`
- **Shape:** 2 layers; hidden 2; 2 heads (1 per head); FFN 8; vocabulary 50,257; context 1,024.
- **Raw unique-weight storage estimate:** 0.392 MiB FP32, 0.196 MiB FP16, or 0.098 MiB INT8. These estimates exclude quantization scales, activations, buffers, ECC, and interfaces; tied embeddings are counted once.
- **Suggested datapath blocks:** token/position embedding store; reused matrix-MAC unit for QKV, attention output, FFN, and logits; causal attention/softmax; residual and LayerNorm units; GELU; activation SRAM and a host/token interface. The model's large vocabulary relative to its tiny hidden width makes the output projection/embedding storage an important design consideration.

The emitted RTL is a back-pressure-aware sequencing shell. It sequences one decode step and contains compile-time model dimensions and operation sequencing only; prompt prefill, KV cache, weight memories, tensor ports, numeric formats, and compute engines must be designed, synthesized, simulated, and validated against the software checkpoint before it can run inference.

```systemverilog
// Generated architectural sketch for sshleifer/tiny-gpt2.
// Control sequencer only: arithmetic, memories, tokenizer, and weight loading
// must be implemented and verified before this can perform inference.
    // One start pulse sequences one decode step; prompt prefill and KV-cache storage
    // are outside this module.
module llm_inference_controller #(
    parameter int HIDDEN_SIZE = 2,
    parameter int NUM_HEADS = 2,
    parameter int HEAD_DIM = 1,
    parameter int FFN_SIZE = 8,
    parameter int NUM_LAYERS = 2,
    parameter int VOCAB_SIZE = 50257,
    parameter int MAX_CONTEXT = 1024
) (
    input  logic clk,
    input  logic rst_n,
    input  logic start, // Pulse to begin one decode step.
    input  logic op_ready,
    output logic busy,
    output logic done,
    output logic op_valid,
    output logic [3:0] op_code,
    output logic [((NUM_LAYERS > 1) ? $clog2(NUM_LAYERS) : 1)-1:0] layer_index
);
    // A downstream datapath decodes op_code and supplies the actual tensor math.
    localparam logic [3:0] OP_EMBED    = 4'd0;
    localparam logic [3:0] OP_ATTN_NORM     = 4'd1;
    localparam logic [3:0] OP_QKV           = 4'd2;
    localparam logic [3:0] OP_ATTENTION     = 4'd3;
    localparam logic [3:0] OP_ATTN_RESIDUAL = 4'd4;
    localparam logic [3:0] OP_FFN_NORM      = 4'd5;
    localparam logic [3:0] OP_FFN_UP        = 4'd6;
    localparam logic [3:0] OP_GELU          = 4'd7;
    localparam logic [3:0] OP_FFN_DOWN      = 4'd8;
    localparam logic [3:0] OP_FFN_RESIDUAL  = 4'd9;
    localparam logic [3:0] OP_FINAL_NORM    = 4'd10;
    localparam logic [3:0] OP_LOGITS        = 4'd11;

    typedef enum logic [3:0] {
        ST_IDLE, ST_EMBED, ST_ATTN_NORM, ST_QKV, ST_ATTENTION,
        ST_ATTN_RESIDUAL, ST_FFN_NORM, ST_FFN_UP, ST_GELU,
        ST_FFN_DOWN, ST_FFN_RESIDUAL, ST_FINAL_NORM, ST_LOGITS, ST_DONE
    } state_t;

    state_t state, next_state;

    always_comb begin
        next_state = state;
        op_valid = 1'b0;
        op_code = 4'd0;
        busy = (state != ST_IDLE) && (state != ST_DONE);
        done = (state == ST_DONE);

        case (state)
            ST_EMBED: begin op_valid = 1'b1; op_code = OP_EMBED; end
            ST_ATTN_NORM: begin op_valid = 1'b1; op_code = OP_ATTN_NORM; end
            ST_QKV: begin op_valid = 1'b1; op_code = OP_QKV; end
            ST_ATTENTION: begin op_valid = 1'b1; op_code = OP_ATTENTION; end
            ST_ATTN_RESIDUAL: begin op_valid = 1'b1; op_code = OP_ATTN_RESIDUAL; end
            ST_FFN_NORM: begin op_valid = 1'b1; op_code = OP_FFN_NORM; end
            ST_FFN_UP: begin op_valid = 1'b1; op_code = OP_FFN_UP; end
            ST_GELU: begin op_valid = 1'b1; op_code = OP_GELU; end
            ST_FFN_DOWN: begin op_valid = 1'b1; op_code = OP_FFN_DOWN; end
            ST_FFN_RESIDUAL: begin op_valid = 1'b1; op_code = OP_FFN_RESIDUAL; end
            ST_FINAL_NORM: begin op_valid = 1'b1; op_code = OP_FINAL_NORM; end
            ST_LOGITS: begin op_valid = 1'b1; op_code = OP_LOGITS; end
            default: begin end
        endcase

        if (state == ST_IDLE && start)
            next_state = ST_EMBED;
        else if (state == ST_DONE)
            next_state = ST_IDLE;
        else if (op_valid && op_ready) begin
            case (state)
                ST_EMBED: next_state = ST_ATTN_NORM;
                ST_ATTN_NORM: next_state = ST_QKV;
                ST_QKV: next_state = ST_ATTENTION;
                ST_ATTENTION: next_state = ST_ATTN_RESIDUAL;
                ST_ATTN_RESIDUAL: next_state = ST_FFN_NORM;
                ST_FFN_NORM: next_state = ST_FFN_UP;
                ST_FFN_UP: next_state = ST_GELU;
                ST_GELU: next_state = ST_FFN_DOWN;
                ST_FFN_DOWN: next_state = ST_FFN_RESIDUAL;
                ST_FFN_RESIDUAL: begin
                    if (layer_index == NUM_LAYERS - 1)
                        next_state = ST_FINAL_NORM;
                    else
                        next_state = ST_ATTN_NORM;
                end
                ST_FINAL_NORM: next_state = ST_LOGITS;
                ST_LOGITS: next_state = ST_DONE;
                default: next_state = ST_IDLE;
            endcase
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            layer_index <= '0;
        end else begin
            state <= next_state;
            if (state == ST_IDLE && start)
                layer_index <= '0;
            else if (state == ST_FFN_RESIDUAL && op_valid && op_ready
                     && layer_index < NUM_LAYERS - 1)
                layer_index <= layer_index + 1'b1;
        end
    end
endmodule
```

## Workload settings worth sweeping

- **Batch size (current: 1):** compare 1, 2, 4, and 8 if memory permits. Larger batches can improve aggregate throughput but often increase per-request latency; this tiny model may not benefit.
- **Prompt length (current: 22 tokens/sequence):** attention and prefill work grow with prompt length. Truncate only if the application can accept the context change.
- **Generation length:** `--max-new-tokens` controls the response cap, so reducing it lowers total work but also shortens the answer; it is not a per-token speed optimization.

## Overall assessment

The run was **not GPU-accelerated**: it ran on CPU while a system GPU was detected but unavailable to this PyTorch build. Optimality is not established; enable a compatible GPU backend and compare end-to-end performance against CPU, since this tiny model may be faster on CPU due to GPU launch overhead.
The largest measured component was **Attention Layer** (49.4% of instrumented component time). Treat shares as diagnostic estimates: hooks and synchronization add overhead, particularly on accelerators.
For a meaningful tuning comparison, rerun with the intended production checkpoint, prompt lengths, batch size, and generation length. Compare tokens/s and end-to-end latency; do not infer a production speedup from this tiny checkpoint.
