"""Checks for the Problem 3 model."""
import unittest
import torch
import model
import model_refined
from model_config import GPTConfig as BaseConfig, check_model_rules
from model_refined_config import GPTConfig, PRESETS


def build(preset):
    settings = dict(dropout=0.1, norm_position="post", pos_encoding="learned", mlp_type="gelu")
    config = GPTConfig(**{**settings, **PRESETS[preset]})
    return model_refined.GPT(config).eval(), config


class RefinedTests(unittest.TestCase):
    def test_baseline_preset_matches_problem_2(self):
        base = model.GPT(BaseConfig()).eval()
        refined, _ = build("baseline")
        refined.load_state_dict(base.state_dict())
        x = torch.randint(512, (2, 128))
        with torch.no_grad():
            torch.testing.assert_close(base(x), refined(x))

    def test_presets_are_causal_and_within_limit(self):
        for name in PRESETS:
            with self.subTest(name), torch.no_grad():
                net, config = build(name)
                check_model_rules(net, config, "model_refined")
                x = torch.randint(512, (2, 128))
                z = x.clone()
                z[:, 60:] = (z[:, 60:] + 1) % 512
                a, b = net(x), net(z)
                torch.testing.assert_close(a[:, :60], b[:, :60], atol=1e-5, rtol=1e-5)
                self.assertFalse(torch.allclose(a[:, 60:], b[:, 60:]))

    def test_rope_depends_on_relative_position(self):
        net, _ = build("rope")
        attention = net.blocks[0].attn
        q, k = torch.randn(32), torch.randn(32)
        rows = model_refined.apply_rope(q.expand(128, 32), attention.rope_cos, attention.rope_sin)
        cols = model_refined.apply_rope(k.expand(128, 32), attention.rope_cos, attention.rope_sin)
        scores = rows @ cols.T
        torch.testing.assert_close(scores[10, 3], scores[107, 100], atol=1e-4, rtol=1e-4)
        self.assertGreater((scores[10, 3] - scores[10, 9]).abs().item(), 1e-3)


if __name__ == "__main__":
    unittest.main()
