import os
import sys
from typing import Optional, Tuple

import torch
from torch import nn

# ---------------------------------------------------------------------
# Set up paths (assuming this script is in simlingo root)
# ---------------------------------------------------------------------
ROOT_DIR = os.getcwd()
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, "tome"))

# ---------------------------------------------------------------------
# ToMe imports
# ---------------------------------------------------------------------
import tome
from tome.merge import bipartite_soft_matching, merge_source, merge_wavg
from tome.utils import parse_r

# ---------------------------------------------------------------------
# InternVL model imports
# ---------------------------------------------------------------------
from pretrained.InternVL2_1B.modeling_intern_vit import (
    InternVisionEncoderLayer,
    InternAttention,
    InternVisionModel,
    InternVisionConfig,
)

# ---------------------------------------------------------------------
# ToMe-aware Attention
# ---------------------------------------------------------------------
class ToMeInternAttention(InternAttention):
    """
    Drop-in replacement for InternAttention that:
      - adds proportional attention bias when token sizes are provided
      - returns both attention output and a merge metric (mean of keys over heads)
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        size: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (B, N, C)
            size: (B, N, 1) or None. If not None, used as proportional attention bias.

        Returns:
            x: (B, N, C) - attended features
            metric: (B, N, D) - merge metric (mean over heads of key vectors)
        """

        B, N, C = hidden_states.shape

        # Compute qkv
        qkv = self.qkv(hidden_states).reshape(
            B, N, 3, self.num_heads, C // self.num_heads
        ).permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv.unbind(0)  # each (B, H, N, D)

        # Optional qk normalization (follows original InternAttention)
        if self.qk_normalization:
            B_, H_, N_, D_ = q.shape
            q = self.q_norm(
                q.transpose(1, 2).flatten(-2, -1)
            ).view(B_, N_, H_, D_).transpose(1, 2)
            k = self.k_norm(
                k.transpose(1, 2).flatten(-2, -1)
            ).view(B_, N_, H_, D_).transpose(1, 2)

        # Attention scores: (B, H, N, N)
        attn = (q * self.scale) @ k.transpose(-2, -1)

        # Proportional attention bias using token sizes
        if size is not None:
            # size: (B, N, 1) -> log(size): (B, N, 1)
            attn = attn + size.log()[:, None, None, :, 0]

        # Softmax and dropout
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # Merge metric: mean of keys over heads -> (B, N, D)
        metric = k.mean(dim=1)

        return x, metric


# ---------------------------------------------------------------------
# ToMe-aware Encoder Layer
# ---------------------------------------------------------------------
class ToMeInternVisionEncoderLayer(InternVisionEncoderLayer):
    """
    Vision encoder layer with ToMe integration.

    Changes:
      - uses ToMeInternAttention which returns (x, metric)
      - applies token merging between attention and MLP
      - tracks token sizes and (optionally) token sources via shared _tome_info
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, N, C)

        Uses shared self._tome_info dict with keys:
            - "r": list of per-layer merge counts (will be popped per layer)
            - "size": token size tensor (B, N, 1) or None
            - "source": optional source mapping for tracing
            - "trace_source": bool
            - "prop_attn": bool
            - "class_token": bool
            - "distill_token": bool
        """
        print(f"[ToMe DEBUG] BEFORE layer tokens = {hidden_states.shape}")
        tome_info = self._tome_info

        # Decide whether to use proportional attention
        attn_size = tome_info["size"] if tome_info["prop_attn"] else None

        # Attention block (layernorm + attn + residual)
        norm_x = self.norm1(hidden_states).to(hidden_states.dtype)
        attn_out, metric = self.attn(norm_x, attn_size)  # ToMeInternAttention

        hidden_states = hidden_states + self.drop_path1(attn_out * self.ls1)

        # ToMe token merging
        r = tome_info["r"].pop(0)  # merge count for this layer
        if r > 0:
            # Initialize token sizes if first time
            if tome_info["size"] is None:
                B, N, _ = hidden_states.shape
                tome_info["size"] = hidden_states.new_ones(B, N, 1)

            merge, _ = bipartite_soft_matching(
                metric,
                r,
                tome_info["class_token"],
                tome_info["distill_token"],
            )

            # Optionally trace token sources
            if tome_info["trace_source"]:
                tome_info["source"] = merge_source(
                    merge, hidden_states, tome_info["source"]
                )

            hidden_states, tome_info["size"] = merge_wavg(
                merge, hidden_states, tome_info["size"]
            )

        print(f"[ToMe DEBUG] AFTER layer tokens = {hidden_states.shape}")
        # MLP block (layernorm + mlp + residual)
        mlp_out = self.mlp(self.norm2(hidden_states).to(hidden_states.dtype))
        hidden_states = hidden_states + self.drop_path2(mlp_out * self.ls2)

        return hidden_states


# ---------------------------------------------------------------------
# ToMe-aware Vision Model wrapper
# ---------------------------------------------------------------------
def make_tome_model_class(base_class):
    """
    Wraps the original model class so that each forward
    reinitializes the ToMe schedule ("r" per layer) and resets size/source.

    Works even if the encoder is nested inside a bigger multimodal model,
    because we count encoder layers by scanning modules instead of
    assuming self.encoder exists.
    """

    class ToMeInternVisionModel(base_class):
        def forward(self, *args, **kwargs):
            # Determine how many vision encoder layers we actually have
            num_layers = self._tome_info.get("num_layers")
            if num_layers is None:
                from pretrained.InternVL2_1B.modeling_intern_vit import InternVisionEncoderLayer
                num_layers = 0
                for m in self.modules():
                    if isinstance(m, InternVisionEncoderLayer):
                        num_layers += 1
                self._tome_info["num_layers"] = num_layers

            # Recompute per-layer r schedule every forward
            self._tome_info["r"] = parse_r(num_layers, self.r)

            # Reset token size and source tracking
            self._tome_info["size"] = None
            self._tome_info["source"] = None

            return super().forward(*args, **kwargs)

    return ToMeInternVisionModel


# ---------------------------------------------------------------------
# Apply ToMe patch to a model
# ---------------------------------------------------------------------
def apply_tome(
    model: InternVisionModel,
    r: int = 0,
    trace_source: bool = False,
    prop_attn: bool = True,
    class_token: bool = True,
    distill_token: bool = False,
) -> InternVisionModel:
    """
    Patch an InternVisionModel to use ToMe.

    Args:
        model: InternVisionModel instance
        r: total tokens to merge per image (distributed over layers)
        trace_source: if True, track where merged tokens came from
        prop_attn: if True, use proportional attention bias based on token size
        class_token: whether model uses a class token to be excluded from merging
        distill_token: whether model uses a distillation token to be excluded

    Returns:
        Patched model (same instance, modified in-place)
    """
    # Wrap model class to manage _tome_info per forward
    ToMeModelClass = make_tome_model_class(model.__class__)
    model.__class__ = ToMeModelClass

    # Global ToMe settings stored on the model
    model.r = r
    model._tome_info = {
        "r": [],  # will be filled before each forward
        "size": None,
        "source": None,
        "trace_source": trace_source,
        "prop_attn": prop_attn,
        "class_token": class_token,
        "distill_token": distill_token,
    }

    # Replace attention and encoder layers
    for module in model.modules():
        if module.__class__.__name__ == "InternVisionEncoderLayer":
            module.__class__ = ToMeInternVisionEncoderLayer
            module._tome_info = model._tome_info
        elif module.__class__.__name__ == "InternAttention":
            module.__class__ = ToMeInternAttention

    return model


# ---------------------------------------------------------------------
# Simple test when run as script
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("Creating InternVisionModel config and model...")
    try:
        config = InternVisionConfig()
        model = InternVisionModel(config)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        model = model.to(dtype=dtype, device=device)

        # Dummy input
        pixel_values = torch.randn(1, 3, 224, 224, device=device, dtype=dtype)

        print("Running dummy input (before ToMe)...")
        with torch.no_grad():
            out_before = model(pixel_values)
        print("Output shape (before ToMe):", out_before.last_hidden_state.shape)

        print("Applying ToMe patch...")
        apply_tome(model, r=8, trace_source=False, prop_attn=True)

        print("Running dummy input (after ToMe)...")
        with torch.no_grad():
            out_after = model(pixel_values)
        print("Output shape (after ToMe):", out_after.last_hidden_state.shape)

        print("ToMe applied successfully.")

    except Exception as e:
        print(f"Error during test run: {e}")
        import traceback

        traceback.print_exc()
