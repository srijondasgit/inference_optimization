def render_systemverilog(dimensions):
    template = """// Generated architectural sketch for @MODEL@.
// Control sequencer only: arithmetic, memories, tokenizer, and weight loading
// must be implemented and verified before this can perform inference.
// One start pulse sequences one decode step; prompt prefill and KV-cache storage
// are outside this module.
module llm_inference_controller #(
    parameter int HIDDEN_SIZE = @HIDDEN@,
    parameter int NUM_HEADS = @HEADS@,
    parameter int HEAD_DIM = @HEAD_DIM@,
    parameter int FFN_SIZE = @FFN@,
    parameter int NUM_LAYERS = @LAYERS@,
    parameter int VOCAB_SIZE = @VOCAB@,
    parameter int MAX_CONTEXT = @CONTEXT@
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
"""
    replacements = {
        "@MODEL@": dimensions["model"],
        "@HIDDEN@": str(dimensions["hidden_size"]),
        "@HEADS@": str(dimensions["num_heads"]),
        "@HEAD_DIM@": str(dimensions["head_dim"]),
        "@FFN@": str(dimensions["ffn_size"]),
        "@LAYERS@": str(dimensions["num_layers"]),
        "@VOCAB@": str(dimensions["vocab_size"]),
        "@CONTEXT@": str(dimensions["max_context"]),
    }
    for key, value in replacements.items():
        template = template.replace(key, value)
    return template


def run(profiler, hardware, total_ms):
    config = profiler.model_config
    model_type = getattr(config, "model_type", None)
    if model_type != "gpt2":
        return {
            "tool": "Hardware Blueprint",
            "latency_ms": None,
            "share_percent": None,
            "calls": "n/a",
            "finding": f"RTL sequencing template not implemented for {model_type or 'unknown model type'}",
            "details": (
                "The current generated controller follows GPT-2 pre-normalization "
                "and residual ordering; emitting it for a different architecture "
                "would be misleading."
            ),
            "recommendation": (
                "Add and review an architecture-specific operation sequence before "
                "generating RTL for this model."
            ),
        }
    hidden = getattr(config, "n_embd", None) or getattr(config, "hidden_size", None)
    layers = getattr(config, "n_layer", None) or getattr(config, "num_hidden_layers", None)
    heads = getattr(config, "n_head", None) or getattr(config, "num_attention_heads", None)
    vocab = getattr(config, "vocab_size", None)
    context = (
        getattr(config, "n_positions", None)
        or getattr(config, "max_position_embeddings", None)
    )
    if not all(isinstance(value, int) and value > 0 for value in (hidden, layers, heads, vocab, context)):
        return {
            "tool": "Hardware Blueprint",
            "latency_ms": None,
            "share_percent": None,
            "calls": "n/a",
            "finding": "model configuration lacks required dimensions",
            "details": "A SystemVerilog sketch could not be generated from this model config.",
            "recommendation": "Add explicit mappings for this model architecture before generating a hardware plan.",
        }

    ffn_size = (
        getattr(config, "n_inner", None)
        or getattr(config, "intermediate_size", None)
        or 4 * hidden
    )
    parameters = profiler.parameter_count
    dimensions = {
        "model": getattr(config, "_name_or_path", None) or "causal-language-model",
        "hidden_size": hidden,
        "num_heads": heads,
        "head_dim": hidden // heads,
        "ffn_size": ffn_size,
        "num_layers": layers,
        "vocab_size": vocab,
        "max_context": context,
        "parameters": parameters,
        "tied_embeddings": bool(getattr(config, "tie_word_embeddings", False)),
        "fp32_weight_mib": parameters * 4 / (1024 * 1024),
        "fp16_weight_mib": parameters * 2 / (1024 * 1024),
        "int8_weight_mib": parameters / (1024 * 1024),
    }
    source = render_systemverilog(dimensions)
    return {
        "tool": "Hardware Blueprint",
        "latency_ms": None,
        "share_percent": None,
        "calls": "n/a",
        "finding": "generated a model-config-specific RTL control sketch",
        "details": (
            f"Derived hidden size {hidden}, {layers} layers, {heads} heads "
            f"(head width {hidden // heads}), FFN width {ffn_size}, vocabulary "
            f"{vocab:,}, and context limit {context:,}. The model has "
            f"{parameters:,} unique parameters; raw weights alone are approximately "
            f"{dimensions['fp32_weight_mib']:.3f} MiB at FP32, "
            f"{dimensions['fp16_weight_mib']:.3f} MiB at FP16, or "
            f"{dimensions['int8_weight_mib']:.3f} MiB at INT8, excluding scales, "
            "activations, buffers, and control logic."
        ),
        "recommendation": (
            "Treat the generated SystemVerilog as a controller/interface sketch, "
            "not a complete inference engine. Add and verify weight/activation "
            "memories, MAC datapaths, causal masking/softmax, GELU, normalization, "
            "residual arithmetic, tokenizer/host interface, and output sampling. "
            "Choose precision, throughput, latency, memory bandwidth, and power "
            "targets before selecting array size or SRAM capacity."
        ),
        "dimensions": dimensions,
        "systemverilog": source,
    }
