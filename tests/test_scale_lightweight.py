"""CPU checks for configuration, strict parent loading and encoder5 surgery.

The constructor/forward smoke check substitutes Identity for CUDA Mamba only;
it does not claim to validate Mamba kernels or segmentation accuracy.
"""

import importlib
import json
import sys
import types
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from model_segmamba.experiment import (
    build_segmamba_model, load_evaluation_model, normalize_experiment,
    normalize_modules, resolve_evaluation_config, validate_training_config,
)
from model_segmamba.projection import Encoder5ProjectionBypass
from monai.networks.blocks.unetr_block import UnetrBasicBlock


ROOT = Path(__file__).resolve().parents[1]


class SmallParent(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder5 = UnetrBasicBlock(3, 4, 8, 3, 1, "instance", res_block=True)
        self.out = nn.Conv3d(8, 4, 1)
        if config.get("modules", {}).get("encoder5_projection_bypass"):
            self.encoder5.layer = Encoder5ProjectionBypass(self.encoder5.layer)

    def forward(self, x):
        return self.out(self.encoder5(x))


class ConfigurationTests(unittest.TestCase):
    def test_unified_config_and_legacy_defaults(self):
        base = json.loads((ROOT / "configs/segmamba.json").read_text(encoding="utf-8-sig"))
        without_comments = {key: value for key, value in base.items() if key != "_comments"}
        self.assertEqual(normalize_experiment(base), normalize_experiment(without_comments))
        self.assertNotIn("_comments", normalize_experiment(base))
        self.assertNotIn("_comments", resolve_evaluation_config(without_comments, base))
        with self.assertRaisesRegex(ValueError, "_comments"):
            normalize_experiment({"modules": {}, "_comments": {"usage": False}})
        with self.assertRaisesRegex(ValueError, "Expected modules"):
            normalize_experiment({"modules": {}, "_comment_typo": "description"})
        for light in (False, True):
            parent = deepcopy(base)
            parent["modules"]["lightweight_decoder2"] = light
            parent["modules"]["encoder5_projection_bypass"] = False
            validate_training_config(parent)
            for bypass in (False, True):
                candidate = deepcopy(parent)
                candidate["modules"]["encoder5_projection_bypass"] = bypass
                config = resolve_evaluation_config(parent, candidate)
                self.assertEqual(tuple(config["modules"][k] for k in
                                       ("lightweight_decoder2", "encoder5_projection_bypass")), (light, bypass))
        self.assertFalse(any(normalize_modules({}).values()))
        self.assertFalse(resolve_evaluation_config({})["modules"]["encoder5_projection_bypass"])

    def test_invalid_switches(self):
        for modules in ({"typo": True}, {"encoder5_projection_bypass": "true"},
                        {"encoder5_projection_bypass": 1}, [],
                        {"et_local_refinement": True, "et_dense_refinement": True}):
            with self.subTest(modules=modules), self.assertRaises(ValueError):
                normalize_modules(modules)

    def test_training_rejects_only_bypass(self):
        for light in (False, True):
            validate_training_config({"modules": {"lightweight_decoder2": light}})
            with self.assertRaisesRegex(ValueError, "evaluation-only"):
                validate_training_config({"modules": {"lightweight_decoder2": light,
                                                      "encoder5_projection_bypass": True}})
        validate_training_config({"model_name": "nnunet-plainconv"})

    def test_parent_matching_and_no_mutation(self):
        parent = {"modules": {"lightweight_decoder2": True}, "seed": 42}
        original = deepcopy(parent)
        target = resolve_evaluation_config(parent, {"modules": {
            "lightweight_decoder2": True, "encoder5_projection_bypass": True}})
        self.assertEqual(parent, original)
        self.assertEqual(target["seed"], 42)
        with self.assertRaisesRegex(ValueError, "lightweight_decoder2"):
            resolve_evaluation_config(parent, {"modules": {"encoder5_projection_bypass": True}})
        with self.assertRaisesRegex(ValueError, "restore deleted"):
            resolve_evaluation_config(target, {"modules": {"lightweight_decoder2": True}})

    def test_combination_keeps_loss_and_refinement(self):
        parent = normalize_experiment({
            "modules": {"et_local_refinement": True, "region_dice": True,
                        "shallow_modality_fusion": True},
            "refinement": {"radius": 3, "margin": 0.2},
            "loss": {"absent_region": {"labels": [4], "channels": [3],
                                       "weight": 0.1, "topk_fraction": 0.01}},
        })
        target = deepcopy(parent)
        target["modules"]["encoder5_projection_bypass"] = True
        self.assertEqual(resolve_evaluation_config(parent, target), target)
        for key in ("loss", "refinement"):
            changed = deepcopy(target)
            del changed[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                resolve_evaluation_config(parent, changed)


class FrozenSurgeryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.parent = SmallParent({}).eval()
        self.state = self.parent.state_dict()
        self.target = {"modules": {"encoder5_projection_bypass": True}}

    def test_exact_projection_and_retained_weights(self):
        x = torch.randn(1, 4, 4, 4, 4)
        layer = self.parent.encoder5.layer
        with torch.no_grad():
            expected = layer.lrelu(layer.norm3(layer.conv3(x)))
        model, surgery = load_evaluation_model(self.state, {}, self.target, SmallParent)
        self.assertIsInstance(model.encoder5.layer, Encoder5ProjectionBypass)
        torch.testing.assert_close(model.encoder5(x), expected, rtol=0, atol=0)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, self.state[key]), key)
        self.assertEqual(surgery["removed_state_keys"], [
            "encoder5.layer.conv1.conv.weight", "encoder5.layer.conv2.conv.weight"])
        self.assertEqual(surgery["parameters_removed"], (4 * 8 + 8 * 8) * 27)
        self.assertEqual(surgery["optimizer_updates"], 0)
        self.assertTrue(surgery["parent_loaded_strictly"])
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertEqual(model(x).shape, (1, 4, 4, 4, 4))

    def test_corrupt_parent_rejected_even_for_deleted_weights(self):
        for key in ("encoder5.layer.conv1.conv.weight", "encoder5.layer.conv3.conv.weight"):
            damaged = dict(self.state)
            del damaged[key]
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                load_evaluation_model(damaged, {}, self.target, SmallParent)
        damaged = dict(self.state)
        damaged["encoder5.layer.conv2.conv.weight"] = torch.zeros(1)
        with self.assertRaises(RuntimeError):
            load_evaluation_model(damaged, {}, self.target, SmallParent)

    def test_switch_off_reloads_intact_parent(self):
        load_evaluation_model(self.state, {}, self.target, SmallParent)
        restored, surgery = load_evaluation_model(self.state, {}, {"modules": {}}, SmallParent)
        self.assertIsNone(surgery)
        x = torch.randn(1, 4, 4, 4, 4)
        with torch.no_grad():
            torch.testing.assert_close(restored(x), self.parent(x), rtol=0, atol=0)
        self.assertIn("encoder5.layer.conv1.conv.weight", self.state)


class StructuralSmokeTests(unittest.TestCase):
    def test_four_combinations_with_mamba_stub(self):
        class MambaIdentity(nn.Identity):
            def __init__(self, **kwargs):
                super().__init__()

        stub = types.ModuleType("mamba_ssm")
        stub.Mamba = MambaIdentity
        # Isolate the constructor module so the stub never becomes a runtime dependency.
        module_name = "model_segmamba.segmamba"
        saved = sys.modules.pop(module_name, None)
        try:
            with patch.dict(sys.modules, {"mamba_ssm": stub}):
                importlib.import_module(module_name)
                counts = {}
                for light in (False, True):
                    source = {"modules": {"lightweight_decoder2": light}}
                    parent = build_segmamba_model(source).eval()
                    self.assertEqual(sum(p.numel() for p in parent.decoder2.parameters()),
                                     27072 if light else 228096)
                    for bypass in (False, True):
                        target = {"modules": {"lightweight_decoder2": light,
                                              "encoder5_projection_bypass": bypass}}
                        model, surgery = load_evaluation_model(parent.state_dict(), source, target)
                        counts[light, bypass] = sum(p.numel() for p in model.parameters())
                        self.assertEqual(isinstance(model.encoder5.layer, Encoder5ProjectionBypass), bypass)
                        with torch.no_grad():
                            image = torch.randn(1, 4, 32, 32, 32)
                            out = model(image)
                            if not light and not bypass:
                                paired_logits, features = model(image, return_features=True)
                                torch.testing.assert_close(paired_logits, out, rtol=0, atol=0)
                                self.assertEqual(features.shape, (1, 48, 32, 32, 32))
                        self.assertEqual(out.shape, (1, 4, 32, 32, 32))
                        self.assertTrue(torch.isfinite(out).all())
                        if bypass:
                            self.assertEqual(surgery["parameters_removed"], 23887872)
                        del model
                    del parent
                self.assertEqual(counts[False, False] - counts[True, False], 201024)
                self.assertEqual(counts[True, False] - counts[True, True], 23887872)
        finally:
            sys.modules.pop(module_name, None)
            if saved is not None:
                sys.modules[module_name] = saved


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
