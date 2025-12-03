import os
import sys
from typing import Optional, Tuple

import torch
from torch import nn

# ---------------------------------------------------------------------
# PATH SETUP
# ---------------------------------------------------------------------
ROOT_DIR = os.getcwd()
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, "tome"))

# ---------------------------------------------------------------------
# TOME IMPORTS
# ---------------------------------------------------------------------
import tome
from tome.merge import bipartite_soft_matching, merge_source, merge_wavg

# ---------------------------------------------------------------------
# INTERNVL IMPORTS
# ---------------------------------------------------------------------
from pretrained.InternVL2_1B.modeling_intern_vit import (
    InternVisionEncoderLayer,
    InternAttention,
    InternVisionModel,
    InternVisionConfig,
)


# ================================================================
# 0. CUSTOM R-SCHEDULE: MERGE ONLY EVERY 3RD LAYER
# ================================================================
def make_every_3_layers_schedule(num_layers: int, r: int):
    """
    Use ToMe ONLY on layers 0, 3, 6, 9, ...
    Other layers get r=0.
    """
    schedule = [0] * num_layers
    for i in range(0, num_layers, 3):   # every 3rd layer
        schedule[i] = r
    return schedule


# ================================================================
# 1. TOME ATTENTION
# ================================================================
class ToMeInternAttention(InternAttention):
    """
    Extends InternAttention to:
      • Apply proportional attention bias
      • Return a merge metric (mean of K over heads)
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        size: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        B, N, C = hidden_states.shape

        # qkv projection
        qkv = self.qkv(hidden_states).reshape(
            B, N, 3, self.num_heads, C // self.num_heads
        ).permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)   # each: (B, H, N, D)

        # qk normalization
        if self.qk_normalization:
            B_, H_, N_, D_ = q.shape
            q = self.q_norm(
                q.transpose(1, 2).flatten(-2, -1)
            ).view(B_, N_, H_, D_).transpose(1, 2)

            k = self.k_norm(
                k.transpose(1, 2).flatten(-2, -1)
            ).view(B_, N_, H_, D_).transpose(1, 2)

        # attention scores
        attn = (q * self.scale) @ k.transpose(-2, -1)

        # proportional attention (token size bias)
        if size is not None:
            attn = attn + size.log()[:, None, None, :, 0]

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        # apply attention
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # merge metric
        metric = k.mean(dim=1)  # (B, N, D)

        return x, metric


# ================================================================
# 2. TOME ENCODER LAYER
# ================================================================
class ToMeInternVisionEncoderLayer(InternVisionEncoderLayer):
    """
    Wraps InternVisionEncoderLayer to:
      • run ToMe attention (metric returned)
      • run token merging between attention and MLP
      • maintain shared tome_info across layers
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        print(f"[ToMe] BEFORE layer tokens = {hidden_states.shape}")

        info = self._tome_info

        # proportional attention?
        attn_size = info["size"] if info["prop_attn"] else None

        # attention block
        norm_x = self.norm1(hidden_states).to(hidden_states.dtype)
        attn_out, metric = self.attn(norm_x, attn_size)

        hidden_states = hidden_states + self.drop_path1(attn_out * self.ls1)

        # ------------------------------------------------------------
        # TOME MERGING (ONLY IF r > 0 FOR THIS LAYER)
        # ------------------------------------------------------------
        r = info["r"].pop(0)
        if r > 0:
            B, N, _ = hidden_states.shape
            if info["size"] is None:
                info["size"] = hidden_states.new_ones(B, N, 1)

            merge, _ = bipartite_soft_matching(
                metric,
                r,
                info["class_token"],
                info["distill_token"],
            )

            if info["trace_source"]:
                info["source"] = merge_source(
                    merge, hidden_states, info["source"]
                )

            hidden_states, info["size"] = merge_wavg(
                merge, hidden_states, info["size"]
            )

        print(f"[ToMe] AFTER layer tokens = {hidden_states.shape}")

        # MLP
        mlp_out = self.mlp(self.norm2(hidden_states).to(hidden_states.dtype))
        hidden_states = hidden_states + self.drop_path2(mlp_out * self.ls2)

        return hidden_states


# ================================================================
# 3. TOME MODEL WRAPPER
# ================================================================
def make_tome_model_class(base_class):
    class ToMeInternVisionModel(base_class):
        def forward(self, *args, **kwargs):

            # count encoder layers once
            num_layers = self._tome_info.get("num_layers", None)
            if num_layers is None:
                num_layers = sum(
                    1
                    for m in self.modules()
                    if isinstance(m, InternVisionEncoderLayer)
                )
                self._tome_info["num_layers"] = num_layers

            # 🔥 CUSTOM R-SCHEDULE:
            # Only merge on layers 0, 3, 6, 9, ...
            self._tome_info["r"] = make_every_3_layers_schedule(
                num_layers, self.r
            )

            # reset token sizes & sources
            self._tome_info["size"] = None
            self._tome_info["source"] = None

            return super().forward(*args, **kwargs)

    return ToMeInternVisionModel


# ================================================================
# 4. APPLY TOME PATCH
# ================================================================
def apply_tome(
    model: InternVisionModel,
    r: int = 0,
    trace_source: bool = False,
    prop_attn: bool = True,
    class_token: bool = True,
    distill_token: bool = False,
) -> InternVisionModel:

    # wrap class
    NewClass = make_tome_model_class(model.__class__)
    model.__class__ = NewClass

    # global ToMe config
    model.r = r
    model._tome_info = {
        "r": [],
        "size": None,
        "source": None,
        "trace_source": trace_source,
        "prop_attn": prop_attn,
        "class_token": class_token,
        "distill_token": distill_token,
    }

    # replace modules
    for module in model.modules():
        if isinstance(module, InternVisionEncoderLayer):
            module.__class__ = ToMeInternVisionEncoderLayer
            module._tome_info = model._tome_info
        elif isinstance(module, InternAttention):
            module.__class__ = ToMeInternAttention

    return model


# ================================================================
# 5. SELF TEST (optional)
# ================================================================
if __name__ == "__main__":
    print("Creating InternVisionModel config...")
    try:
        config = InternVisionConfig()
        model = InternVisionModel(config)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        model = model.to(device=device, dtype=dtype)

        pixel_values = torch.randn(1, 3, 224, 224, device=device, dtype=dtype)

        print("Running baseline...")
        out1 = model(pixel_values)
        print("Baseline:", out1.last_hidden_state.shape)

        print("Applying ToMe (every 3rd layer)...")
        apply_tome(model, r=8)

        out2 = model(pixel_values)
        print("After ToMe:", out2.last_hidden_state.shape)

    except Exception as e:
        print("ERROR:", e)
        import traceback
        traceback.print_exc()
