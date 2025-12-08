import torch
from torch import nn
import torch.nn.functional as F
from typing import List, Optional
from transformers import AutoModel
import warnings


class LingoInternVLModel(nn.Module):
    """
    Wrapper around InternVL2 (InternVLChatModel) used in SimLingo.

    Strategy:
      - DO NOT monkeypatch InternVL's extract_feature.
      - Try self.model.extract_feature(pixel_values) first (original behavior).
      - If that fails (e.g. ToMe breaks internal reshape), fallback to:
            vision_out = self.model.vision_model(pixel_values)
            vit        = vision_out.last_hidden_state  # (B, N, Dv)
      - Then linearly project Dv -> C_embed (LM hidden size) with a small nn.Linear.
      - In replace_placeholder_tokens, align #visual tokens with #<IMG_CONTEXT> tokens
        by truncation/repetition.
    """

    def __init__(self, variant, *args, **kwargs):
        super().__init__()

        # HuggingFace InternVLChatModel
        self.model = AutoModel.from_pretrained(variant, trust_remote_code=True)
        self.downsample_ratio = 0.5              # or whatever you want
        self.select_layer = -1                   # use last hidden state
        self.ps_version = 'v2'                   # prevents transpose warning

        vision_dim = self.model.config.vision_config.hidden_size

        # Language hidden size (LLaMA or other)
        try:
            lm_dim = self.model.language_model.config.hidden_size
        except:
            lm_dim = self.model.config.text_config.hidden_size

        # self.mlp1 = nn.Linear(vision_dim, lm_dim, bias=False)
        
        # Language vocab size
        try:
            self.num_embeddings = self.model.language_model.model.embed_tokens.num_embeddings
        except Exception:
            self.num_embeddings = self.model.language_model.vocab_size

        self.use_global_img = None
        self.processor = None

        # Lazy projection from vision dim -> LM dim (created on first use)
        self.vision_projection: Optional[nn.Linear] = None
    
    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        x = x.reshape(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.reshape(
            n,
            int(h * scale_factor),
            int(w * scale_factor),
            int(c / (scale_factor * scale_factor)),
        )

        if self.ps_version == 'v1':
            warnings.warn(
                "In ps_version 'v1', the height and width have not been swapped back"
            )
        else:
            x = x.permute(0, 2, 1, 3).contiguous()

        return x

    def extract_feature(self, pixel_values):
        # 1. Get raw ViT output
        if self.select_layer == -1:
            vit_embeds = self.model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
                return_dict=True
            ).last_hidden_state
        else:
            vit_embeds = self.model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
                return_dict=True
            ).hidden_states[self.select_layer]

        vit_embeds = vit_embeds[:, 1:, :]    # drop CLS
        # print("vit embeddings", vit_embeds.shape)

        if vit_embeds.size(1) < vit_embeds.size(-1):
            # print("inside if condition")
            # 2. (B, N, C) -> (B, C, N)
            vit_embeds = vit_embeds.permute(0, 2, 1)
            vit_embeds = F.interpolate(vit_embeds, size=1024, mode="linear", align_corners=False)
            vit_embeds = vit_embeds.permute(0, 2, 1)
            # print("vit embeddings", vit_embeds.shape)

        # 3. reshape to image grid
        h = w = int(vit_embeds.size(1) ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.size(0), h, w, -1)
        # print("vit embeddings", vit_embeds.shape)

        # 4. pixel shuffle downsample
        vit_embeds = self.pixel_shuffle(
            vit_embeds, scale_factor=self.downsample_ratio
        )
        # print("vit embeddings", vit_embeds.shape)

        # 5. flatten back to tokens
        vit_embeds = vit_embeds.reshape(vit_embeds.size(0), -1, vit_embeds.size(-1))
        # print("vit embeddings", vit_embeds.shape)
        # 6. Projection MLP
        # mlp = nn.Linear(4*1024, 896, bias=False)

        vit_embeds = self.model.mlp1(vit_embeds)
        # print("vit embeddings", vit_embeds.shape)

        return vit_embeds
    # ---------------------------------------------------------------------
    # Helper: get visual features with ToMe-safe fallback and projection
    # ---------------------------------------------------------------------
    def _get_visual_features(
        self,
        pixel_values: torch.FloatTensor,
        C_embed: int,
    ) -> torch.FloatTensor:
        """
        Returns visual features with last dimension = C_embed.

        Steps:
          1) Try self.model.extract_feature(pixel_values) (original InternVL path).
          2) If that raises, fallback to:
                vision_out = self.model.vision_model(pixel_values)
                vit        = vision_out.last_hidden_state or vision_out[0]
             which typically gives (B, N, Dv).
          3) Flatten to (N_total_tokens, Dv).
          4) If Dv != C_embed, apply a learnable projection Dv -> C_embed.
        """
        try:
            image_features = self.model.extract_feature(pixel_values)
        except Exception as e:
            print(f"[LingoInternVLModel] WARN: extract_feature failed, fallback: {repr(e)}")
            if not hasattr(self.model, "vision_model"):
                raise RuntimeError(
                    "InternVLChatModel has no vision_model; cannot fallback."
                ) from e

            vision_out = self.model.vision_model(pixel_values)
            if hasattr(vision_out, "last_hidden_state"):
                image_features = vision_out.last_hidden_state  # (B, N, Dv)
            else:
                image_features = vision_out[0]

        # Normalize to 2D: (N_total_tokens, Dv)
        if image_features.dim() == 3:
            Bv, Nv, Dv = image_features.shape
            image_features = image_features.reshape(Bv * Nv, Dv)
        elif image_features.dim() == 2:
            Dv = image_features.size(-1)
        else:
            raise ValueError(
                f"Unexpected image_features shape {image_features.shape}, expected 2D or 3D."
            )

        # Project to LM hidden dim if needed
        Dv = image_features.size(-1)
        if Dv != C_embed:
            if self.vision_projection is None:
                print(f"[LingoInternVLModel] Creating vision_projection: {Dv} -> {C_embed}")
                self.vision_projection = nn.Linear(Dv, C_embed, bias=False)
            self.vision_projection = self.vision_projection.to(
                image_features.device, dtype=image_features.dtype
            )
            image_features = self.vision_projection(image_features)  # (N_total_tokens, C_embed)

        return image_features  # (N_total_tokens, C_embed)

    # ---------------------------------------------------------------------
    # Main fusion method used by SimLingo
    # ---------------------------------------------------------------------
    def replace_placeholder_tokens(
        self,
        adaptor_dict: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        placeholder_values: Optional[List[dict]] = None,
        wp_encoder: Optional[nn.Module] = None,
    ):
        # Resolve tokenizer from processor
        if 'tokenizer' in self.processor.__dict__:
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = self.processor

        IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
        img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.img_context_token_id = img_context_token_id

        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.model.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.model.config.output_hidden_states
        )
        return_dict = (
            return_dict
            if return_dict is not None
            else self.model.config.use_return_dict
        )

        if inputs_embeds is None:
            # 1. Get text embeddings & IDs
            inputs_embeds = adaptor_dict['language_inputs']   # (B, L, D)
            input_ids = adaptor_dict['language__ids']         # (B, L)
            B_text, L_text, C_embed = inputs_embeds.shape

            # ---------------------------------------------------------
            # 2a. Replace waypoint / placeholder tokens
            # ---------------------------------------------------------
            smallest_added_id = self.tokenizer.additional_special_tokens_ids[0]
            special_ids_raw = input_ids[(input_ids >= smallest_added_id)]
            if special_ids_raw.numel() > 0:
                special_ids = torch.tensor(
                    list(set(special_ids_raw.tolist())),
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                ).view(-1, 1, 1)
            else:
                special_ids = torch.empty((0, 1, 1), device=input_ids.device, dtype=input_ids.dtype)

            batch_size, seq_len = input_ids.shape

            if special_ids.size(0) > 0 and placeholder_values is not None and len(placeholder_values) > 0:
                wp_encoder_dtype = wp_encoder.mlp[0].weight.dtype

                mask = input_ids == special_ids
                cumsum_mask = torch.cumsum(mask.float(), dim=2)
                first_occurrence_mask = (cumsum_mask == 1) & mask

                first_occurrences = torch.argmax(first_occurrence_mask.float(), dim=2)
                first_occurrences = first_occurrences.transpose(0, 1)

                special_token_pos = first_occurrences.nonzero()

                coords = [
                    torch.tensor(
                        placeholder_values[b_id][special_ids[key_id].item()],
                        device=input_ids.device,
                        dtype=wp_encoder_dtype,
                    )
                    for key_id, b_id in zip(special_token_pos[:, 1], special_token_pos[:, 0])
                ]
                coords_length_org = [len(coord) for coord in coords]

                if len(coords_length_org) > 0:
                    coords_cat = torch.cat(coords)

                    wp_embeds = wp_encoder(coords_cat.unsqueeze(0)).squeeze(0)
                    wp_embeds = torch.split(wp_embeds, coords_length_org)

                    first_occurrences_filtered = [
                        first_occurrences[i] for i in special_token_pos[:, 0]
                    ]

                    for i, (pos, first_occurrence) in enumerate(
                        zip(special_token_pos, first_occurrences_filtered)
                    ):
                        start = first_occurrence[pos[1]]
                        end = start + coords_length_org[i]
                        inputs_embeds[pos[0], start:end] = wp_embeds[i]

            # ---------------------------------------------------------
            # 2b. Merge text and images
            # ---------------------------------------------------------
            if (
                pixel_values is not None
                and input_ids.shape[1] != 1
                and pixel_values.size(0) > 0
            ):
                all_pixel_values = [pixel_values]
                all_image_features = []

                for pixel_values_tmp in all_pixel_values:
                    BS, T, NP, C, H, W = pixel_values_tmp.shape
                    assert T == 1, "Only one frame is supported for now"

                    pixel_values_tmp = pixel_values_tmp.view(BS, NP, C, H, W)

                    if pixel_values_tmp.dim() == 5:
                        pixel_values_tmp = pixel_values_tmp.reshape(BS * NP, C, H, W)
                    elif pixel_values_tmp.dim() != 4:
                        raise ValueError(
                            f"pixel_values of shape {pixel_values_tmp.shape}, "
                            f"expect to be of 4 or 5 dimensions"
                        )

                    # print("Pixel values shape: ", pixel_values_tmp.shape)

                    # ToMe-safe visual features -> (N_total_tokens, C_embed)
                    # image_features = self._get_visual_features(pixel_values_tmp, C_embed)
                    # image_features = self.model.extract_feature(pixel_values_tmp)
                    image_features = self.extract_feature(pixel_values_tmp)
                    # print("Pixel {} to Features {} shape: ".format(pixel_values_tmp.shape, image_features.shape))
                    image_features = image_features.reshape(-1, C_embed)
                    all_image_features.append(image_features)
                    # print("Obtained visual features.", len(all_image_features))

                vit_embeds = torch.cat(all_image_features, dim=0)  # (N_vit, C_embed)
                # print("Concatenated visual features shape: ", vit_embeds.shape)
                BS = inputs_embeds.size(0)
                N_embed = inputs_embeds.size(1)
                inputs_embeds_flat = inputs_embeds.reshape(BS * N_embed, C_embed)
                input_ids_flat = input_ids.reshape(BS * N_embed)

                selected = (input_ids_flat == self.img_context_token_id)
                n_selected = int(selected.sum().item())
                n_vit = vit_embeds.size(0)

                if n_selected > 0 and n_vit > 0:
                    if n_vit >= n_selected:
                        use_vit = vit_embeds[:n_selected]
                    else:
                        repeat = (n_selected + n_vit - 1) // n_vit
                        use_vit = vit_embeds.repeat(repeat, 1)[:n_selected]

                    inputs_embeds_flat[selected] = use_vit

                inputs_embeds = inputs_embeds_flat.reshape(BS, N_embed, C_embed)
                input_ids = input_ids_flat.reshape(BS, N_embed)

            elif (
                pixel_values is not None
                and input_ids.shape[1] != 1
                and pixel_values.size(0) == 0
            ):
                # No images
                pass

            adaptor_dict['language_inputs'] = inputs_embeds
            start_id = adaptor_dict['perm'][:, 0]

            for b, i in enumerate(start_id):
                adaptor_dict['inputs'][b][: len(adaptor_dict['language_inputs'][b]) - i] = \
                    inputs_embeds[b][i:]

        return adaptor_dict
