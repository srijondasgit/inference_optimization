import unittest
from types import SimpleNamespace

from probe_plugins.hardware_blueprint import run


class HardwareBlueprintTests(unittest.TestCase):
    def setUp(self):
        config = SimpleNamespace(
            model_type="gpt2",
            _name_or_path="sshleifer/tiny-gpt2",
            n_embd=2,
            n_layer=2,
            n_head=2,
            n_inner=None,
            n_positions=1024,
            vocab_size=50257,
            tie_word_embeddings=True,
        )
        self.profiler = SimpleNamespace(model_config=config, parameter_count=102714)

    def test_generates_model_sized_gpt2_controller(self):
        result = run(self.profiler, {}, 0)

        self.assertIn("parameter int HIDDEN_SIZE = 2", result["systemverilog"])
        self.assertIn("parameter int FFN_SIZE = 8", result["systemverilog"])
        self.assertIn("parameter int VOCAB_SIZE = 50257", result["systemverilog"])
        self.assertIn("ST_FINAL_NORM", result["systemverilog"])
        self.assertEqual(result["dimensions"]["parameters"], 102714)
        self.assertAlmostEqual(
            result["dimensions"]["int8_weight_mib"], 102714 / 1024 / 1024
        )

    def test_does_not_apply_gpt2_sequence_to_other_architectures(self):
        self.profiler.model_config.model_type = "llama"

        result = run(self.profiler, {}, 0)

        self.assertNotIn("systemverilog", result)
        self.assertIn("not implemented", result["finding"])


if __name__ == "__main__":
    unittest.main()
