"""Visual encoders implementing BaseVisualEncoder (CNN, ViT, SigLIP/CLIP)."""

from __future__ import annotations

import math
from typing import Any

import timm
import torch
import torch.nn as nn

from vicaption.contracts.interfaces import BaseVisualEncoder
from vicaption.contracts.types import EncoderOutput
from vicaption.utils.logging_utils import get_logger

logger = get_logger("encoders")


def _freeze_module(mod: nn.Module) -> None:
    for p in mod.parameters():
        p.requires_grad = False


def _has_trainable_params(mod: nn.Module) -> bool:
    return any(p.requires_grad for p in mod.parameters())


class TimmCNNEncoder(BaseVisualEncoder):
    """Spatial CNN visual encoder backed by `timm` (ConvNeXt, ResNet, etc.)."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = False,
        d_model: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.d_model = d_model

        backbone: Any = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
        )
        self.backbone = backbone
        feat_channels = int(backbone.feature_info.channels()[-1])
        self.proj = nn.Sequential(
            nn.Linear(feat_channels, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(feat_channels, d_model),
            nn.LayerNorm(d_model),
        )

    def _run_backbone(self, images: torch.Tensor) -> list[torch.Tensor]:
        if _has_trainable_params(self.backbone):
            return self.backbone(images)
        with torch.no_grad():
            return self.backbone(images)

    def forward(self, images: torch.Tensor) -> EncoderOutput:
        # images: (B, 3, H, W)
        try:
            feats = self._run_backbone(images)
        except RuntimeError as exc:
            if (
                "unable to find an engine" in str(exc).lower()
                and hasattr(torch.backends, "cudnn")
                and torch.backends.cudnn.enabled
            ):
                logger.warning(
                    "cuDNN engine lookup failed for %s (%s); disabling cuDNN and retrying.",
                    self.backbone_name,
                    exc,
                )
                torch.backends.cudnn.enabled = False
                feats = self._run_backbone(images)
            else:
                raise
        fmap = feats[-1]  # (B, C, H', W') or channel-last in some models
        if fmap.ndim != 4:
            raise ValueError(f"Expected 4D CNN feature map, got shape {tuple(fmap.shape)}")
        bsz, c, h_grid, w_grid = fmap.shape
        tokens = fmap.flatten(2).transpose(1, 2)  # (B, H'*W', C)
        pooled = tokens.mean(dim=1)  # (B, C)
        grid_features = self.proj(tokens)  # (B, N, d_model)
        global_feature = self.global_proj(pooled)  # (B, d_model)
        return EncoderOutput(
            grid_features=grid_features,
            global_feature=global_feature,
            spatial_hw=(int(h_grid), int(w_grid)),
        )

    def freeze_backbone(self) -> None:
        _freeze_module(self.backbone)

    def unfreeze_top_stages(self, n_stages: int = 2) -> None:
        if n_stages <= 0:
            self.freeze_backbone()
            return
        children = list(self.backbone.children())
        _freeze_module(self.backbone)
        for child in children[-n_stages:]:
            for p in child.parameters():
                p.requires_grad = True

    def export_arch_meta(self) -> dict[str, Any]:
        return {
            "type": "timm_cnn",
            "backbone": self.backbone_name,
            "d_model": self.d_model,
            "use_tiny_offline": False,
        }


class ViTEncoder(BaseVisualEncoder):
    """Vision Transformer / Swin spatial encoder backed by `timm`."""

    def __init__(
        self,
        backbone_name: str = "vit_tiny_patch16_224",
        pretrained: bool = False,
        d_model: int = 256,
        dropout: float = 0.1,
        image_size: int | None = None,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.d_model = d_model
        kwargs: dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
        if image_size is not None and "vit" in backbone_name.lower():
            kwargs["img_size"] = image_size
        backbone: Any = timm.create_model(backbone_name, **kwargs)
        self.backbone = backbone
        in_dim = int(backbone.num_features)
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 0))
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, images: torch.Tensor) -> EncoderOutput:
        if _has_trainable_params(self.backbone):
            feats = self.backbone.forward_features(images)
        else:
            with torch.no_grad():
                feats = self.backbone.forward_features(images)
        if feats.ndim == 4:
            # e.g. Swin NHWC or NCHW
            if feats.shape[-1] == self.backbone.num_features:
                h_grid, w_grid = int(feats.shape[1]), int(feats.shape[2])
                patch_tokens = feats.flatten(1, 2)
            else:
                h_grid, w_grid = int(feats.shape[2]), int(feats.shape[3])
                patch_tokens = feats.flatten(2).transpose(1, 2)
            pooled = patch_tokens.mean(dim=1)
        else:
            # (B, prefix + N_patches, D)
            if self.num_prefix_tokens > 0:
                pooled = feats[:, 0, :]
                patch_tokens = feats[:, self.num_prefix_tokens :, :]
            else:
                patch_tokens = feats
                pooled = patch_tokens.mean(dim=1)
            n_patches = int(patch_tokens.size(1))
            side = int(math.isqrt(n_patches))
            h_grid = side if side * side == n_patches else 1
            w_grid = n_patches // h_grid

        return EncoderOutput(
            grid_features=self.proj(patch_tokens),
            global_feature=self.global_proj(pooled),
            spatial_hw=(h_grid, w_grid),
        )

    def freeze_backbone(self) -> None:
        _freeze_module(self.backbone)

    def unfreeze_top_stages(self, n_stages: int = 2) -> None:
        if n_stages <= 0:
            self.freeze_backbone()
            return
        _freeze_module(self.backbone)
        if hasattr(self.backbone, "blocks"):
            blocks = list(self.backbone.blocks)
            for blk in blocks[-n_stages:]:
                for p in blk.parameters():
                    p.requires_grad = True
            if hasattr(self.backbone, "norm"):
                for p in self.backbone.norm.parameters():
                    p.requires_grad = True
        else:
            for child in list(self.backbone.children())[-n_stages:]:
                for p in child.parameters():
                    p.requires_grad = True

    def export_arch_meta(self) -> dict[str, Any]:
        return {
            "type": "vit",
            "backbone": self.backbone_name,
            "d_model": self.d_model,
            "use_tiny_offline": False,
        }


class SigLIPCLIPEncoder(BaseVisualEncoder):
    """SigLIP / CLIP visual encoder (supports exact offline config reconstruction)."""

    def __init__(
        self,
        backbone_name: str = "google/siglip2-base-patch16-224",
        pretrained: bool = False,
        d_model: int = 256,
        dropout: float = 0.1,
        image_size: int = 128,
        patch_size: int = 16,
        vision_config_dict: dict[str, Any] | None = None,
        use_tiny_offline: bool = False,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.d_model = d_model
        self.use_tiny_offline = bool(use_tiny_offline)

        self.backbone: Any
        if pretrained:
            if "siglip" in backbone_name.lower():
                from transformers import SiglipVisionModel

                self.backbone = SiglipVisionModel.from_pretrained(
                    backbone_name, local_files_only=local_files_only
                )
                self.is_clip_prefix = False
            else:
                from transformers import CLIPVisionModel

                self.backbone = CLIPVisionModel.from_pretrained(
                    backbone_name, local_files_only=local_files_only
                )
                self.is_clip_prefix = True
            hidden_size = int(self.backbone.config.hidden_size)
        elif vision_config_dict is not None:
            if "siglip" in backbone_name.lower() or vision_config_dict.get("model_type") == "siglip_vision_model":
                from transformers import SiglipVisionConfig, SiglipVisionModel

                siglip_cfg = SiglipVisionConfig.from_dict(dict(vision_config_dict))
                self.backbone = SiglipVisionModel(siglip_cfg)
                self.is_clip_prefix = False
            else:
                from transformers import CLIPVisionConfig, CLIPVisionModel

                clip_cfg = CLIPVisionConfig.from_dict(dict(vision_config_dict))
                self.backbone = CLIPVisionModel(clip_cfg)
                self.is_clip_prefix = True
            hidden_size = int(self.backbone.config.hidden_size)
        else:
            from transformers import SiglipVisionConfig, SiglipVisionModel

            tiny_cfg = SiglipVisionConfig(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_channels=3,
                image_size=image_size,
                patch_size=patch_size,
            )
            self.backbone = SiglipVisionModel(tiny_cfg)
            self.is_clip_prefix = False
            self.use_tiny_offline = True
            hidden_size = int(tiny_cfg.hidden_size)

        self.proj = nn.Sequential(
            nn.Linear(hidden_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(hidden_size, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, images: torch.Tensor) -> EncoderOutput:
        # Handle arbitrary image sizes gracefully when using offline tiny config
        target_size = int(getattr(self.backbone.config, "image_size", images.shape[-1]))
        if images.shape[-1] != target_size or images.shape[-2] != target_size:
            images = nn.functional.interpolate(
                images, size=(target_size, target_size), mode="bilinear", align_corners=False
            )
        if _has_trainable_params(self.backbone):
            outputs = self.backbone(pixel_values=images)
        else:
            with torch.no_grad():
                outputs = self.backbone(pixel_values=images)
        seq = outputs.last_hidden_state  # (B, N [+1 for CLIP], D)
        if self.is_clip_prefix and seq.size(1) > 1:
            pooled = seq[:, 0, :]
            patch_tokens = seq[:, 1:, :]
        else:
            patch_tokens = seq
            pooled = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else seq.mean(dim=1)

        n_patches = int(patch_tokens.size(1))
        side = int(math.isqrt(n_patches))
        h_grid = side if side * side == n_patches else 1
        w_grid = n_patches // h_grid
        return EncoderOutput(
            grid_features=self.proj(patch_tokens),
            global_feature=self.global_proj(pooled),
            spatial_hw=(h_grid, w_grid),
        )

    def freeze_backbone(self) -> None:
        _freeze_module(self.backbone)

    def unfreeze_top_stages(self, n_stages: int = 2) -> None:
        if n_stages <= 0:
            self.freeze_backbone()
            return
        _freeze_module(self.backbone)
        layers = None
        if hasattr(self.backbone, "vision_model") and hasattr(self.backbone.vision_model, "encoder"):
            layers = list(self.backbone.vision_model.encoder.layers)
        elif hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layers"):
            layers = list(self.backbone.encoder.layers)
        if layers:
            for layer in layers[-n_stages:]:
                for p in layer.parameters():
                    p.requires_grad = True

    def export_arch_meta(self) -> dict[str, Any]:
        return {
            "type": "siglip_clip",
            "backbone": self.backbone_name,
            "d_model": self.d_model,
            "is_clip_prefix": self.is_clip_prefix,
            "use_tiny_offline": self.use_tiny_offline,
            "vision_config_dict": self.backbone.config.to_dict(),
        }


def build_encoder(cfg: dict[str, Any], image_size: int | None = None) -> BaseVisualEncoder:
    """Instantiate a visual encoder from a plain config dictionary."""
    enc_type = str(cfg.get("type", "timm_cnn")).lower()
    pretrained = bool(cfg.get("pretrained", False))
    use_tiny_offline = bool(cfg.get("use_tiny_offline", False))
    backbone = str(cfg.get("backbone", "resnet18"))
    if use_tiny_offline and not pretrained and cfg.get("fallback_backbone"):
        backbone = str(cfg["fallback_backbone"])
    d_model = int(cfg.get("d_model", 256))
    dropout = float(cfg.get("dropout", 0.1))

    if enc_type == "timm_cnn":
        return TimmCNNEncoder(
            backbone_name=backbone,
            pretrained=pretrained,
            d_model=d_model,
            dropout=dropout,
        )
    if enc_type == "vit":
        return ViTEncoder(
            backbone_name=backbone,
            pretrained=pretrained,
            d_model=d_model,
            dropout=dropout,
            image_size=image_size,
        )
    if enc_type == "siglip_clip":
        return SigLIPCLIPEncoder(
            backbone_name=backbone,
            pretrained=pretrained,
            d_model=d_model,
            dropout=dropout,
            image_size=image_size or 128,
            vision_config_dict=cfg.get("vision_config_dict"),
            use_tiny_offline=use_tiny_offline,
            local_files_only=bool(cfg.get("local_files_only", False)),
        )
    raise ValueError(f"Unsupported encoder type: {enc_type}")
