from . import attention, ffn, hardware_blueprint, normalization, output_projection, residuals

PLUGINS = (
    ffn,
    attention,
    residuals,
    normalization,
    output_projection,
    hardware_blueprint,
)
