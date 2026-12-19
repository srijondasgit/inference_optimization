import statistics
import time

import torch
from torch import nn


TIMED_CATEGORIES = ("ffn", "attention", "normalization", "output_projection")


class ComponentProfiler:
    def __init__(self, model, device):
        self.device = device
        self.model_config = model.config
        self.parameter_count = sum(parameter.numel() for parameter in model.parameters())
        self.timings = {category: [] for category in TIMED_CATEGORIES}
        self.outputs = {category: {} for category in TIMED_CATEGORIES}
        self.residuals = {}
        self.handles = []
        self.starts = {}
        self._attach(model)

    @staticmethod
    def _category(name, module):
        leaf = name.lower().split(".")[-1]
        class_name = module.__class__.__name__.lower()
        if leaf == "mlp" or class_name in ("gpt2mlp", "llamamlp"):
            return "ffn"
        if leaf in ("attn", "self_attn", "attention"):
            return "attention"
        if leaf == "lm_head" or leaf in ("output_projection", "output_layer"):
            return "output_projection"
        if isinstance(module, nn.LayerNorm) or leaf.startswith("ln_") or "norm" in leaf:
            return "normalization"
        return None

    @staticmethod
    def _first_tensor(value):
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, (tuple, list)):
            for item in value:
                tensor = ComponentProfiler._first_tensor(item)
                if tensor is not None:
                    return tensor
        if isinstance(value, dict):
            for item in value.values():
                tensor = ComponentProfiler._first_tensor(item)
                if tensor is not None:
                    return tensor
        return None

    def _attach(self, model):
        for name, module in model.named_modules():
            category = self._category(name, module)
            if category is not None:
                self._attach_timed(category, name, module)
            if name and (
                module.__class__.__name__.lower().endswith("block")
                and (".h." in name or ".layers." in name)
            ):
                self._attach_residual(name, module)

    def _attach_timed(self, category, name, module):
        key = (category, name)

        def pre_hook(_module, _inputs):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.starts[key] = time.perf_counter()

        def post_hook(_module, _inputs, output):
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            started = self.starts.pop(key, None)
            if started is not None:
                self.timings[category].append((time.perf_counter() - started) * 1000)
            tensor = self._first_tensor(output)
            if tensor is not None:
                self.outputs[category][name] = tensor.detach()

        self.handles.extend(
            (module.register_forward_pre_hook(pre_hook), module.register_forward_hook(post_hook))
        )

    def _attach_residual(self, name, module):
        def hook(_module, inputs, output):
            before = self._first_tensor(inputs)
            after = self._first_tensor(output)
            if before is not None and after is not None and before.shape == after.shape:
                self.residuals[name] = (before.detach(), after.detach())

        self.handles.append(module.register_forward_hook(hook))

    def start(self):
        return self

    def stop(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def median_ms(self, category):
        values = self.timings[category]
        return statistics.median(values) if values else None

    @staticmethod
    def tensor_statistics(tensors):
        if not tensors:
            return None
        values = torch.cat(
            [tensor.float().reshape(-1).cpu() for tensor in tensors]
        )
        return {
            "finite_fraction": torch.isfinite(values).float().mean().item(),
            "rms": values.square().mean().sqrt().item(),
            "elements": values.numel(),
        }

    def output_statistics(self, category):
        return self.tensor_statistics(list(self.outputs[category].values()))

    def residual_statistics(self):
        if not self.residuals:
            return None
        ratios = []
        finite_fractions = []
        for before, after in self.residuals.values():
            x = before.float().reshape(-1).cpu()
            y = after.float().reshape(-1).cpu()
            finite_fractions.append(torch.isfinite(y).float().mean().item())
            denominator = x.square().mean().sqrt().item()
            numerator = (y - x).square().mean().sqrt().item()
            if denominator > 0:
                ratios.append(numerator / denominator)
        return {
            "blocks": len(self.residuals),
            "median_update_to_input_rms": (
                statistics.median(ratios) if ratios else None
            ),
            "finite_fraction": min(finite_fractions) if finite_fractions else None,
        }
