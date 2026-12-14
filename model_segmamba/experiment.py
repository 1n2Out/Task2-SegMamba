"""Shared experiment configuration for training and frozen evaluation."""

import math
from copy import deepcopy

from light_training.loss.boundary_interface import normalize_boundary_interface
from light_training.loss.lesion_hard import normalize_lesion_hard
from light_training.loss.confusion_contrast import normalize_confusion_contrast
from model_segmamba.et_refinement import DEFAULT_MARGIN, DEFAULT_RADIUS


MODULE_DEFAULTS = {
    "shallow_modality_fusion": False,
    "region_dice": False,
    "et_local_refinement": False,
    "et_dense_refinement": False,
    "lightweight_decoder2": False,
    "encoder5_projection_bypass": False,
    "complementary_scan": False,
    "direction_gate": False,
}


def normalize_modules(modules):
    if not isinstance(modules, dict):
        raise ValueError("SegMamba modules must be a JSON object")
    for name, enabled in modules.items():
        if name not in MODULE_DEFAULTS:
            raise ValueError(f"Unknown SegMamba module: {name}")
        if not isinstance(enabled, bool):
            raise ValueError(f"SegMamba module {name} must be true or false")
    if modules.get("et_local_refinement") and modules.get("et_dense_refinement"):
        raise ValueError("Select either local refinement or its dense control")
    return {**MODULE_DEFAULTS, **modules}


def normalize_experiment(experiment):
    if not isinstance(experiment, dict) or "modules" not in experiment or experiment.keys() - {"modules", "loss", "refinement", "_comments"}:
        raise ValueError("Expected modules with optional loss, refinement and _comments settings")
    comments = experiment.get("_comments", {})
    if not isinstance(comments, dict) or any(not isinstance(value, str) for value in comments.values()):
        raise ValueError("_comments must be an object containing text descriptions")
    # Documentation is accepted at the file boundary but excluded from effective settings.
    settings = {"modules": normalize_modules(experiment["modules"])}
    local = settings["modules"]["et_local_refinement"]
    if "refinement" in experiment and not local:
        raise ValueError("refinement parameters require et_local_refinement")
    if local:
        params = experiment.get("refinement", {})
        if not isinstance(params, dict) or params.keys() - {"radius", "margin"}:
            raise ValueError("refinement accepts radius and margin")
        radius, margin = params.get("radius", DEFAULT_RADIUS), params.get("margin", DEFAULT_MARGIN)
        if type(radius) is not int or radius < 0:
            raise ValueError("refinement radius must be a nonnegative integer")
        if type(margin) not in (int, float) or not 0 <= margin <= 1:
            raise ValueError("refinement margin must be a probability difference in [0, 1]")
        settings["refinement"] = {"radius": radius, "margin": margin}
    if "loss" in experiment:
        loss = experiment["loss"]
        supported_losses = {"absent_region", "lesion_hard", "confusion_contrast", "boundary_interface"}
        if not isinstance(loss, dict) or not loss or loss.keys() - supported_losses:
            raise ValueError("The loss object accepts " + ", ".join(sorted(supported_losses)) + "; omit it to disable")
        settings["loss"] = deepcopy(loss)
        if "absent_region" in loss:
            region = loss["absent_region"]
            if not isinstance(region, dict) or region.keys() != {"labels", "channels", "weight", "topk_fraction"}:
                raise ValueError("absent_region requires labels, channels, weight and topk_fraction")
            if not region["labels"] or not region["channels"]:
                raise ValueError("absent_region labels and channels must be nonempty")
            if not math.isfinite(region["weight"]) or region["weight"] <= 0 or not 0 < region["topk_fraction"] <= 1:
                raise ValueError("absent_region requires weight > 0 and 0 < topk_fraction <= 1")
        if "lesion_hard" in loss:
            settings["loss"]["lesion_hard"] = normalize_lesion_hard(loss["lesion_hard"])
        if "confusion_contrast" in loss:
            settings["loss"]["confusion_contrast"] = normalize_confusion_contrast(loss["confusion_contrast"])
            if len(loss) != 1 or settings["modules"]["region_dice"]:
                raise ValueError("confusion_contrast first-stage runs require CE without other auxiliary losses")
        if "boundary_interface" in loss:
            settings["loss"]["boundary_interface"] = normalize_boundary_interface(loss["boundary_interface"])
            if len(loss) != 1 or settings["modules"]["region_dice"]:
                raise ValueError("boundary_interface requires CE without other auxiliary losses")
    return settings


def build_segmamba_model(config):
    from model_segmamba.segmamba import SegMamba

    modules = normalize_modules(config.get("modules", {}))
    return SegMamba(
        in_chans=4,
        out_chans=4,
        shallow_modality_fusion=modules["shallow_modality_fusion"],
        et_local_refinement=modules["et_local_refinement"],
        et_dense_refinement=modules["et_dense_refinement"],
        lightweight_decoder2=modules["lightweight_decoder2"],
        encoder5_projection_bypass=modules["encoder5_projection_bypass"],
        complementary_scan=modules["complementary_scan"],
        direction_gate=modules["direction_gate"],
        **config.get("refinement", {}),
    )


def validate_training_config(config):
    if normalize_modules(config.get("modules", {}))["encoder5_projection_bypass"]:
        raise ValueError(
            "encoder5_projection_bypass is an evaluation-only frozen variant; "
            "train its parent model with this switch false, then evaluate with --config"
        )


def resolve_evaluation_config(source_config, experiment=None):
    """Only the bypass may change; omitted module flags default to false."""
    source = normalize_experiment({
        "modules": source_config.get("modules", {}),
        **{key: source_config[key] for key in ("loss", "refinement") if key in source_config},
    })
    target = source if experiment is None else normalize_experiment(experiment)
    differences = [
        name for name in MODULE_DEFAULTS if name != "encoder5_projection_bypass"
        and source["modules"][name] != target["modules"][name]
    ]
    differences += [key for key in ("loss", "refinement") if source.get(key) != target.get(key)]
    if differences:
        raise ValueError(
            "Evaluation config must match the parent checkpoint except for "
            "encoder5_projection_bypass; differing settings: " + ", ".join(differences)
        )
    if source["modules"]["encoder5_projection_bypass"] and not target["modules"]["encoder5_projection_bypass"]:
        raise ValueError("Cannot restore deleted convolutions; select the original parent checkpoint to disable bypass")
    config = deepcopy(source_config)
    config.update(deepcopy(target))
    return config


def load_evaluation_model(state_dict, source_config, target_config, model_factory=None):
    """Strictly load the parent before any frozen surgery, never relax checkpoint loading."""
    from model_segmamba.projection import apply_encoder5_projection_bypass

    experiment = {key: target_config[key] for key in ("modules", "loss", "refinement") if key in target_config}
    target_config = resolve_evaluation_config(source_config, experiment)
    model = (model_factory or build_segmamba_model)(source_config)
    model.load_state_dict(state_dict, strict=True)
    surgery = None
    if target_config["modules"]["encoder5_projection_bypass"]:
        if not normalize_modules(source_config.get("modules", {}))["encoder5_projection_bypass"]:
            surgery = apply_encoder5_projection_bypass(model)
            surgery["parent_loaded_strictly"] = True
        model.requires_grad_(False)
    model.eval()
    return model, surgery
