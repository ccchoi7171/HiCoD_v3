"""Live LoRA routing, opening gradients and checkpoint replay on tiny LTX video blocks."""

import unittest

import torch

from hicod.oaca import _linear_value, install_oaca, parameter_groups, trainable_manifest
from tests.fixtures import joint_case, make_model, oaca_config, predict
from training.stage2.objective import oaca_loss


def _loss(model, case):
    return oaca_loss(case[0], predict(model, case), case[1], None, {"type": "masked_flow_matching"}).total


class GradientTest(unittest.TestCase):
    def test_gradient_order_and_frozen_backbone(self):
        for mode in ("v_only", "qkv"):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(mode=mode, dtype=dtype):
                    model = make_model(dtype)
                    case = joint_case(model)
                    assert model.transformer is not None
                    base = model.transformer.get_base_model()
                    frozen = {name: p.detach().clone() for name, p in model.named_parameters()}
                    base.set_gradient_checkpointing(True)
                    module = install_oaca(base, oaca_config(mode))
                    self.assertEqual(
                        {id(p) for p in model.parameters() if p.requires_grad},
                        {id(p) for p in module.parameters()},
                    )
                    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3)
                    for step in range(3):
                        optimizer.zero_grad(set_to_none=True)
                        _loss(model, case).backward()
                        for name, param in module.named_parameters():
                            self.assertIsNotNone(param.grad, name)
                            self.assertTrue(torch.isfinite(param.grad).all(), name)
                            if ".A." in name or ".B." in name:
                                opens = 2 if ".A." in name else 1
                                self.assertEqual(bool(param.grad.count_nonzero()), step >= opens, name)
                        for block in module.blocks:
                            self.assertGreater(block.gate.grad.abs(), 0)
                            if mode == "qkv":
                                self.assertGreater(block.key.weight.grad.norm(), 0)
                                self.assertEqual(bool(block.query.weight.grad.count_nonzero()), step >= 1)
                        optimizer.step()
                    for name, param in model.named_parameters():
                        if name in frozen:
                            self.assertIsNone(param.grad, name)
                            torch.testing.assert_close(param, frozen[name], rtol=0, atol=0)

    def test_checkpoint_replay_matches_direct_role_dispatch(self):
        for mode in ("v_only", "qkv"):
            with self.subTest(mode=mode):
                model = make_model()
                case = joint_case(model, ids=(0, 1, 5))
                assert model.transformer is not None
                base = model.transformer.get_base_model()
                cfg = oaca_config(mode)
                cfg["context_lora"]["dropout"] = 0.2
                cfg["memory_query_blocks"] = 1
                module = install_oaca(base, cfg)
                for p in parameter_groups(base)["cooperative"]:
                    p.requires_grad_(True)
                for p in module.parameters():
                    torch.nn.init.normal_(p, std=0.05)
                manifest = trainable_manifest(base)
                self.assertEqual(len(manifest), sum(p.requires_grad for p in model.parameters()))
                parameter_ids = [id(p) for g in parameter_groups(base).values() for p in g]
                self.assertEqual(len(set(parameter_ids)), len(parameter_ids))
                comparisons = []
                for enabled in (False, True):
                    model.zero_grad(set_to_none=True)
                    base.set_gradient_checkpointing(enabled)
                    torch.manual_seed(88)
                    output = predict(model, case)
                    loss = output.float().square().mean()
                    loss.backward()
                    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
                    comparisons.append((output.detach(), grads))
                torch.testing.assert_close(*comparisons, rtol=0, atol=0)

    def test_cooperative_and_context_value_share_projection_without_bias(self):
        model = make_model()
        assert model.transformer is not None
        base = model.transformer.get_base_model()
        module = install_oaca(base, oaca_config())
        to_v = base.transformer_blocks[0].attn1.to_v
        x = torch.randn(1, 13, 64)
        self.assertGreater(to_v.bias.norm(), 0)
        torch.testing.assert_close(_linear_value(to_v, x), to_v(x) - to_v.bias, rtol=1e-5, atol=1e-6)
        calls: dict[str, list[int]] = {}
        for i, block in enumerate(module.blocks):
            for key, layer in block.context.items():
                name = f"{i}.{key}"
                calls[name] = []
                layer.register_forward_pre_hook(lambda _, args, name=name: calls[name].append(args[0].shape[1]))
        case = joint_case(model)
        predict(model, case)
        for i in range(2):
            for target in ("q", "out", "ff_in", "ff_out"):
                self.assertEqual(calls[f"{i}.{target}"], [48])
            (length,) = calls[f"{i}.k"]
            self.assertNotEqual(length, 48)
            self.assertEqual(calls[f"{i}.v"], [length, 48])
        before = {k: list(v) for k, v in calls.items()}
        predict(model, case, disable_oaca=True)
        self.assertEqual(calls, before)
