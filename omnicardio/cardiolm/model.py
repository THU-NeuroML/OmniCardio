# Author: Zheyu Wang
"""Autoregressive modeling of multimodal waveform tokens."""

from __future__ import annotations
from math import isfinite

import torch
from torch import nn

from omnicardio.cardiolm.config import LMConfig
from omnicardio.cardiolm.sequence import add_key_padding, build_global_mask
from omnicardio.cardiolm.attention import TransformerForCardioLM


def _select_code(logits: torch.Tensor, sample: bool, temperature: float,
                 generator: torch.Generator | None) -> torch.Tensor:
    if not sample:
        return logits.argmax(dim=-1)
    probabilities = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)


class CardioLM(nn.Module):
    def __init__(self, config: LMConfig) -> None:
        super().__init__()

        self.config = config

        self.codebook_embeddings = nn.ModuleList([
            nn.Embedding(config.codebook_size, config.d_model)
            for _ in range(config.num_codebooks)
        ])

        self.special_token_embeddings = nn.Embedding(config.num_modalities*2, config.d_model)

        self.task_embeddings = nn.Embedding(config.num_tasks, config.d_model)

        self.dropout_layer = nn.Dropout(config.dropout)

        self.global_transformer = TransformerForCardioLM(
            d_model=config.d_model,
            nhead=config.nhead,
            mlp_ratio=config.mlp_ratio,
            dropout=config.dropout,
            rope_period=config.num_modalities + 1,
            num_layers=config.global_layers,
        )
        if config.num_codebooks > 1:
            self.local_transformer = TransformerForCardioLM(
                d_model=config.d_model,
                nhead=config.nhead,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
                rope_period=config.num_modalities + 1,
                num_layers=config.local_layers,
            )

        self.global_head = nn.Linear(config.d_model, config.codebook_size)
        if config.num_codebooks > 1:
            self.local_head = nn.Linear(config.d_model, config.codebook_size)

    def _embed_levels(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum codebook embeddings at each position, mapping [B,T,Q] to [B,T,D]."""
        embeddings = self.codebook_embeddings[0](codes[..., 0])
        for layer in range(1, self.config.num_codebooks):
            embeddings = embeddings + self.codebook_embeddings[layer](codes[..., layer])
        return embeddings

    def build_teacher_forcing_inputs(
        self,
        batch: dict[str, object],
        condition_layout: dict[str, torch.Tensor],
        compression_factor: int,
        *,
        history_codes: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Construct condition, control and target-history tokens and their attention mask."""

        target_codes = batch['target_codes'] # [B, T, Q]
        target_modalities = batch['target_modality'] # [B]
        task_id = batch['task_id'] # [B]
        loss_mask = batch['loss_mask'] # [B, T]

        batch_size, target_len, _ = target_codes.shape
        device = target_codes.device
        condition_len = condition_layout['max_length']
        if history_codes is None:
            history_codes = target_codes
        elif (
            self.config.num_codebooks != 1
            or history_codes.shape != target_codes.shape
            or history_codes.dtype != torch.long
            or history_codes.device != device
        ):
            raise ValueError("Generated history must be q0 long codes matching the target shape and device.")

        content_embeddings = self._embed_levels(condition_layout['codes']) # [B, L, D]
        special_embeddings = self.special_token_embeddings(condition_layout['special_ids']) # [B, L, D]
        condition_tokens = torch.where(
            condition_layout['is_content'].unsqueeze(-1), # [B, L, 1]
            content_embeddings, special_embeddings
        )
        condition_tokens = condition_tokens.masked_fill(
            condition_layout['key_padding'].unsqueeze(-1),
            0.0
        )

        task_token = self.task_embeddings(task_id).unsqueeze(1) # [B, 1, D]
        target_bos_token = self.special_token_embeddings(2 * target_modalities).unsqueeze(1) # [B, 1, D]

        # The last history code does not predict any supervised position.
        history_tokens = self._embed_levels(history_codes[:, :-1]) # [B, T-1, D]
        history_padding = ~loss_mask[:, 1:] # [B, T-1]
        history_tokens = history_tokens.masked_fill(
            history_padding.unsqueeze(-1),
            0.0,
        )
        tokens = torch.cat([condition_tokens, task_token, target_bos_token, history_tokens], dim=1) # [B, L+2+T-1, D]
        tokens = self.dropout_layer(tokens)

        control_padding = torch.zeros(batch_size, 2, dtype=torch.bool, device=device) # [B, 2]
        key_padding = torch.cat([condition_layout['key_padding'], control_padding, history_padding], dim=1)

        target_offset = batch['target_start_sample'].to(torch.float32) / compression_factor # [B]
        task_position = torch.zeros(batch_size, 1, dtype=torch.float32, device=device) # [B, 1]
        target_open_position = target_offset.unsqueeze(-1) # [B, 1]
        history_positions = (
            target_offset.unsqueeze(1)
            + torch.arange(1, target_len, dtype=torch.float32, device=device).unsqueeze(0)
        ) # [B, T-1]
        position_ids = torch.cat(
            (
                condition_layout['position_ids'],
                task_position,
                target_open_position,
                history_positions
            ),
            dim=1,
        )

        task_modality = torch.zeros(batch_size, 1, dtype=torch.long, device=device) # [B, 1]
        target_modality = (target_modalities + 1).unsqueeze(-1).expand(-1, target_len)
        modality_ids = torch.cat([condition_layout['modality_ids'], task_modality, target_modality], dim=1)

        allowed = build_global_mask(
            condition_length=condition_len,
            target_length=target_len,
            device=device,
        )
        allowed = add_key_padding(allowed, key_padding)

        return {
            "tokens": tokens,                # [B,N,D]
            "allowed": allowed,              # [B,1,N,N]
            "position_ids": position_ids,    # [B,N]
            "modality_ids": modality_ids,    # [B,N]
            "key_padding": key_padding,      # [B,N]
            "target_start": condition_len + 1,
        }

    def forward_global(
        self,
        global_inputs: dict[str, object],
    ) -> torch.Tensor:
        """Return global states for target positions with shape [B,T,D]."""

        hidden = self.global_transformer(
            global_inputs['tokens'],
            allowed=global_inputs['allowed'],
            pos_ids=global_inputs['position_ids'],
            mod_ids=global_inputs['modality_ids'],
        )

        return hidden[:, global_inputs['target_start']:, :]

    def build_local_inputs(
        self,
        target_hidden: torch.Tensor,
        target_codes: torch.Tensor,
    ) -> torch.Tensor:
        """
        target_hidden: [B, T, D]
        target_codes: [B, T, Q]

        return [B*T, Q, D] for local transformer
        """
        batch_size, target_len, _ = target_hidden.shape

        local_tokens = [target_hidden]
        for level in range(self.config.num_codebooks - 1):
            level_tokens = self.codebook_embeddings[level](target_codes[:,:,level]) # [B, T, D]
            local_tokens.append(level_tokens)
        local_inputs = torch.stack(local_tokens, dim=2) # [B, T, Q, D]

        return local_inputs.reshape(
            batch_size * target_len,
            self.config.num_codebooks,
            self.config.d_model
        )

    def forward_local(
        self,
        target_hidden: torch.Tensor,
        target_codes: torch.Tensor,
        target_modalities: torch.Tensor,
    ) -> torch.Tensor:
        """
        target_hidden: [B, T, D]
        target_codes: [B, T, Q]
        target_modalities: [B]

        return [B, T, Q, D]
        """
        batch_size, target_len, _ = target_hidden.shape
        num_codebooks = self.config.num_codebooks
        device = target_hidden.device

        # [B*T, Q, D]
        local_inputs = self.build_local_inputs(target_hidden, target_codes)

        # each rvq level can attend to itself and earlier levels
        allowed = torch.ones(
            num_codebooks, num_codebooks,
            dtype=torch.bool, device=device,
        ).tril()[None, None, :, :] # [1, 1, Q, Q]

        # Position within rvq-level sequence
        position_ids = torch.arange(
            num_codebooks, device=device
        ).unsqueeze(0).expand(batch_size * target_len, -1 ) # [B*T, Q]

        modality_ids = (
            (target_modalities+1) # [B]
            .repeat_interleave(target_len) # [B*T]
            .unsqueeze(-1) # [B*T, 1]
            .expand(-1, num_codebooks) # [B*T, Q]
        )

        local_hidden = self.local_transformer(
            local_inputs,
            allowed=allowed,
            pos_ids=position_ids,
            mod_ids=modality_ids,
        ) # [B*T, Q, D]

        return local_hidden.reshape(batch_size, target_len, num_codebooks, self.config.d_model)

    def predict_logits(
        self,
        target_hidden: torch.Tensor,
        target_codes: torch.Tensor,
        target_modalities: torch.Tensor,
    ) -> torch.Tensor:
        """
        target_hidden: [B,T,D]
        target_codes: [B,T,Q]
        target_modalities: [B]

        return [B,T,Q, codebook_size]
        """
        # predict q0 from global representation
        global_logits = self.global_head(target_hidden) # [B, T, codebook_size]
        if self.config.num_codebooks == 1:
            return global_logits.unsqueeze(2) # [B, T, 1, codebook_size]

        # predict q1~qQ from local representation
        local_hidden = self.forward_local(target_hidden, target_codes, target_modalities) # [B, T, Q, D]
        local_logits = self.local_head(local_hidden[:,:,1:,:]) # [B, T, Q-1, codebook_size]

        return torch.cat(
            [global_logits.unsqueeze(2), local_logits], dim=2
        ) # [B,T,Q,codebook_size]

    def forward(
        self,
        batch: dict[str, object],
        condition_layout: dict[str, torch.Tensor],
        compression_factor: int,
        *,
        history_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Score true targets with teacher-forced or supplied q0 history.

        1. build inputs from encoded conditions and targets
        2. build global inputs, position, modality, attention mask,
        3. global transformer forward, get target hidden representation
        4. predict logits for each rvq level
        5. logits

        return:
            logits: [B, T, Q, codebook_size]
        """
        global_inputs = self.build_teacher_forcing_inputs(
            batch=batch, condition_layout=condition_layout, compression_factor=compression_factor,
            history_codes=history_codes,
        )
        target_hiddent = self.forward_global(global_inputs) # [B, T, D]
        logits = self.predict_logits(
            target_hidden=target_hiddent,
            target_codes=batch['target_codes'],
            target_modalities=batch['target_modality'],
        ) # [B, T, Q, codebook_size]

        return logits

    @torch.no_grad()
    def sample_next_token(
        self,
        next_hidden: torch.Tensor,
        target_modalities: torch.Tensor,
        sample: bool = False,
        temperature: float = 1.0,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        next hidden [B,D]
        target_modalities: [B]

        returns:
            next_codes: [B,Q]
        """
        if sample and (not isfinite(temperature) or temperature <= 0):
            raise ValueError(f"Temperature={temperature} must be finite and positive when sampling.")

        batch_size = next_hidden.shape[0]
        next_codes = torch.zeros(batch_size, self.config.num_codebooks, dtype=torch.long, device=next_hidden.device)
        next_codes[:, 0] = _select_code(self.global_head(next_hidden), sample, temperature, generator)
        for level in range(1, self.config.num_codebooks):
            local_hidden = self.forward_local(
                target_hidden=next_hidden.unsqueeze(1),
                target_codes=next_codes.unsqueeze(1),
                target_modalities=target_modalities,
            )
            logits = self.local_head(local_hidden[:,0,level,:])
            next_codes[:, level] = _select_code(logits, sample, temperature, generator)

        return next_codes

    @torch.no_grad()
    def generate(
        self,
        condition_layout: dict[str, object],
        target_modalities: torch.Tensor,
        task_ids: torch.Tensor,
        target_start_sample: torch.Tensor,
        prediction_length: int,
        compression_factor: int,
        sample: bool = False,
        temperature: float = 1.0,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """
        Generate target RVQ codes using conditions and generated history.

        target_modalities:   [B]
        task_ids:            [B]
        target_start_sample: [B]

        Returns:
            generated: [B, prediction_length, Q]
        """
        batch_size = target_modalities.shape[0]
        device = target_modalities.device

        generated = torch.zeros(
            batch_size, prediction_length, self.config.num_codebooks,
            dtype=torch.long, device=device,
        )

        for step in range(prediction_length):
            # Previous generated tokens + one placeholder for the next token.
            batch = {
                "target_codes": generated[:, :step + 1, :],
                "target_modality": target_modalities,
                "target_start_sample": target_start_sample,
                "task_id": task_ids,
                "loss_mask": torch.ones(batch_size, step + 1, dtype=torch.bool, device=device),
            }

            global_inputs = self.build_teacher_forcing_inputs(
                batch=batch,
                condition_layout=condition_layout,
                compression_factor=compression_factor,
            )

            target_hidden = self.forward_global(global_inputs)

            next_codes = self.sample_next_token(
                next_hidden=target_hidden[:, -1, :],
                target_modalities=target_modalities,
                sample=sample,
                temperature=temperature,
                generator=generator,
            )

            generated[:, step, :] = next_codes

        return generated

    @torch.no_grad()
    def generate_cached(
        self,
        condition_layout: dict[str, object],
        target_modalities: torch.Tensor,
        task_ids: torch.Tensor,
        target_start_sample: torch.Tensor,
        prediction_length: int,
        compression_factor: int,
        sample: bool = False,
        temperature: float = 1.0,
        *,
        generator: torch.Generator | None = None,
        teacher_codes: torch.Tensor | None = None,
        use_model_feedback: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate q0 history in FP32 with batch-local KV caches.

        Greedy decoding is the default. Sampling can use a device-local generator.
        When both feedback tensors are supplied, each false mask entry feeds the
        corresponding teacher token into the cache in place of the model token.
        """
        if self.config.num_codebooks != 1:
            raise ValueError("Cached generation supports q0 decoding only.")
        if sample and (not isfinite(temperature) or temperature <= 0):
            raise ValueError(f"Temperature={temperature} must be finite and positive when sampling.")
        if prediction_length < 0:
            raise ValueError("Prediction length must be nonnegative.")
        if any(parameter.dtype != torch.float32 for parameter in self.parameters()):
            raise ValueError("Cached generation requires FP32 model parameters.")

        batch_size = target_modalities.shape[0]
        device = target_modalities.device
        generated = torch.empty(batch_size, prediction_length, 1, dtype=torch.long, device=device)
        if (teacher_codes is None) != (use_model_feedback is None):
            raise ValueError("Scheduled feedback requires both teacher codes and a model-feedback mask.")
        if teacher_codes is not None and (
            teacher_codes.shape != generated.shape or teacher_codes.dtype != torch.long
            or teacher_codes.device != device or use_model_feedback.shape != generated.shape[:2]
            or use_model_feedback.dtype != torch.bool or use_model_feedback.device != device
        ):
            raise ValueError("Scheduled feedback tensors must match the q0 history shape and device.")
        if prediction_length == 0:
            return generated

        was_training = self.training
        if device.type == "cuda":
            matmul_precision = torch.get_float32_matmul_precision()
            cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            self.eval()
            if device.type == "cuda":
                torch.set_float32_matmul_precision("highest")
                torch.backends.cudnn.allow_tf32 = False
            with torch.autocast(device_type=device.type, enabled=False):
                self._decode_cached(
                    generated, condition_layout, target_modalities, task_ids,
                    target_start_sample, compression_factor, sample, temperature, generator,
                    teacher_codes, use_model_feedback,
                )
        finally:
            if device.type == "cuda":
                torch.set_float32_matmul_precision(matmul_precision)
                torch.backends.cudnn.allow_tf32 = cudnn_tf32
            self.train(was_training)
        return generated

    def _decode_cached(
        self,
        generated: torch.Tensor,
        condition_layout: dict[str, object],
        target_modalities: torch.Tensor,
        task_ids: torch.Tensor,
        target_start_sample: torch.Tensor,
        compression_factor: int,
        sample: bool,
        temperature: float,
        generator: torch.Generator | None,
        teacher_codes: torch.Tensor | None,
        use_model_feedback: torch.Tensor | None,
    ) -> None:
        batch_size, prediction_length, _ = generated.shape
        prefix_batch = {
            # A one-position target builds the condition, task and target BOS only.
            "target_codes": generated[:, :1],
            "target_modality": target_modalities,
            "target_start_sample": target_start_sample,
            "task_id": task_ids,
            "loss_mask": torch.ones(batch_size, 1, dtype=torch.bool, device=generated.device),
        }
        prefix = self.build_teacher_forcing_inputs(prefix_batch, condition_layout, compression_factor)
        prefix_length = prefix["tokens"].shape[1]
        cache = self.global_transformer.allocate_kv_cache(
            prefix["tokens"], prefix_length + prediction_length - 1,
        )
        hidden = self.global_transformer(
            prefix["tokens"], prefix["allowed"], prefix["position_ids"], prefix["modality_ids"],
            kv_cache=cache,
        )
        logits = self.global_head(hidden[:, -1])
        next_code = _select_code(logits, sample, temperature, generator)
        if teacher_codes is not None:
            next_code = torch.where(use_model_feedback[:, 0], next_code, teacher_codes[:, 0, 0])
        generated[:, 0, 0] = next_code

        # The one-token query can attend to every valid key already in its cache.
        # Prefix padding stays masked for all later target positions.
        target_keys = prefix["key_padding"].new_ones((batch_size, prediction_length - 1))
        key_valid = torch.cat((~prefix["key_padding"], target_keys), dim=1)[:, None, None, :]
        target_position = prefix["position_ids"][:, -1:]
        target_modality = prefix["modality_ids"][:, -1:]
        for step in range(1, prediction_length):
            cache_start = prefix_length + step - 1
            hidden = self.global_transformer(
                self._embed_levels(generated[:, step - 1:step]),
                key_valid[..., :cache_start + 1], target_position + step, target_modality,
                kv_cache=cache, cache_start=cache_start,
            )
            logits = self.global_head(hidden[:, 0])
            next_code = _select_code(logits, sample, temperature, generator)
            if teacher_codes is not None:
                next_code = torch.where(use_model_feedback[:, step], next_code, teacher_codes[:, step, 0])
            generated[:, step, 0] = next_code
