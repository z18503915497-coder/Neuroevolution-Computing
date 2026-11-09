"""Model registry."""

from .deep_mlp import DeepMLP, theoretical_chi
from .residual_mlp import ResidualBlock, ResidualMLP
from .small_cnn import SmallCNN


def build_model(config: dict):
    model_cfg = config["model"]
    name = str(model_cfg["name"]).lower()
    if name in {"small_cnn", "smallcnn"}:
        return SmallCNN(
            width=int(model_cfg["width"]),
            depth=int(model_cfg["depth"]),
            num_classes=int(model_cfg.get("num_classes", 10)),
        )
    if name in {"deep_mlp", "mlp"}:
        return DeepMLP(
            input_dim=int(model_cfg.get("input_dim", 784)),
            num_classes=int(model_cfg.get("num_classes", 10)),
            width=int(model_cfg["width"]),
            depth=int(model_cfg["depth"]),
            activation=str(model_cfg.get("activation", "relu")),
            norm=str(model_cfg.get("norm", "none")),
            init=str(model_cfg.get("init", "he")),
            gaussian_sigma=model_cfg.get("gaussian_sigma"),
        )
    if name in {"residual_mlp", "resmlp"}:
        return ResidualMLP(
            input_dim=int(model_cfg.get("input_dim", 784)),
            num_classes=int(model_cfg.get("num_classes", 10)),
            width=int(model_cfg["width"]),
            depth=int(model_cfg["depth"]),
            activation=str(model_cfg.get("activation", "relu")),
            norm=str(model_cfg.get("norm", "none")),
            init=str(model_cfg.get("init", "he")),
            gaussian_sigma=model_cfg.get("gaussian_sigma"),
            residual_alpha=str(model_cfg.get("residual_alpha", "one")),
        )
    raise ValueError(f"unknown model: {model_cfg['name']}")


__all__ = [
    "SmallCNN",
    "DeepMLP",
    "ResidualMLP",
    "ResidualBlock",
    "theoretical_chi",
    "build_model",
]
