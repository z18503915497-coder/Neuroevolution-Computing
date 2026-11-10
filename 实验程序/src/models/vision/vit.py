from __future__ import annotations

import torch
from torch import nn
from torchvision.models.vision_transformer import VisionTransformer


class ViTTiny(nn.Module):
    """DeiT-Ti width/heads with the reduced depth required by the Lab 2 CPU variant."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        num_layers: int = 3,
        num_heads: int = 3,
        hidden_dim: int = 192,
        mlp_dim: int = 768,
        num_classes: int = 10,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.image_size = int(image_size)
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.model = VisionTransformer(
            image_size=self.image_size,
            patch_size=self.patch_size,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            hidden_dim=int(hidden_dim),
            mlp_dim=int(mlp_dim),
            num_classes=int(num_classes),
        )

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        b, c, h, w = images.shape
        p = self.patch_size
        if h != self.image_size or w != self.image_size:
            raise ValueError("unexpected image size")
        patches = images.reshape(b, c, h // p, p, w // p, p)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)
        return patches

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        b, n, dim = patches.shape
        p = self.patch_size
        h = w = self.image_size
        c = dim // (p * p)
        x = patches.reshape(b, h // p, w // p, c, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)
        return x

    def sequence_length(self) -> int:
        return self.num_patches + 1

    def _tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = self.model._process_input(x)
        batch = x.shape[0]
        cls = self.model.class_token.expand(batch, -1, -1)
        x = torch.cat([cls, x], dim=1)
        return self.model.encoder.dropout(x + self.model.encoder.pos_embedding)

    def forward_features(self, x: torch.Tensor, return_intermediate: bool = False):
        x = self._tokens(x)
        intermediates = []
        for block in self.model.encoder.layers:
            x = block(x)
            intermediates.append(x[:, 0])
        feats = x[:, 0]
        if return_intermediate:
            return feats, intermediates
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.heads(self.forward_features(x))


def build_vit_tiny(num_classes: int = 10, patch_size: int = 4) -> ViTTiny:
    return ViTTiny(num_classes=num_classes, patch_size=patch_size)
