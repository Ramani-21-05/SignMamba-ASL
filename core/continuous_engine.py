"""
Continuous ASL-to-English Translation Engine (`RecursiveSignMambaTranslator` + `ContinuousSignCTCEngine`).
Loads Phase 1B / Phase 1C checkpoints (`phase1b_best.pt`, `phase1b_encoder_ctc.pt`, or future Phase 1C)
and runs pure-PyTorch Chunked Mamba-2 SSD + RoPE Attention + K-step Recursive Refinement + T5 decoding.
"""

from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from SignMamba_ASL.core.extractor import TOTAL_HOLISTIC_DIM, extract_holistic_region_features
from SignMamba_ASL.core.mamba2_ssd import (
    ChunkedMamba2SSD,
    DepthwiseTemporalConv,
    RoPESelfAttention,
)

PRODUCT_ROOT = Path(__file__).resolve().parent.parent
P1C_TRANSLATOR_CKPT = PRODUCT_ROOT / "checkpoints" / "phase1c_best.pt"
P1B_TRANSLATOR_CKPT = PRODUCT_ROOT / "checkpoints" / "phase1b_best.pt"
P1C_CTC_CKPT = PRODUCT_ROOT / "checkpoints" / "phase1c_encoder_ctc.pt"
P1B_CTC_CKPT = PRODUCT_ROOT / "checkpoints" / "phase1b_encoder_ctc.pt"
DEFAULT_CONT_TRANSLATOR_CKPT = P1C_TRANSLATOR_CKPT if P1C_TRANSLATOR_CKPT.exists() else P1B_TRANSLATOR_CKPT
DEFAULT_CONT_CTC_CKPT = P1C_CTC_CKPT if P1C_CTC_CKPT.exists() else P1B_CTC_CKPT

REGION_RAW_DIMS = {"lh": 126, "rh": 126, "body": 40, "face": 56}


class RecursiveMambaConformerCore(nn.Module):
    def __init__(
        self,
        d_model: int = 192,
        num_heads: int = 6,
        d_state: int = 16,
        chunk_size: int = 16,
        max_steps: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.step_emb = nn.Embedding(max_steps, d_model)
        self.anchor_fuse = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model))
        self.mamba = ChunkedMamba2SSD(d_model=d_model, d_state=d_state, d_conv=4, expand=2, chunk_size=chunk_size)
        self.tconv = DepthwiseTemporalConv(d_model=d_model, kernel_size=7, dropout=dropout)
        self.attn = RoPESelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        ff_hidden = d_model * 2
        self.ffn_in = nn.Linear(d_model, ff_hidden * 2, bias=False)
        self.ffn_out = nn.Linear(ff_hidden, d_model, bias=False)
        self.step_gate = nn.Parameter(torch.full((d_model,), 0.5))
        self.drop = nn.Dropout(dropout)

    def forward_step(
        self,
        z: torch.Tensor,
        x_anchor: torch.Tensor,
        step_idx: int,
        valid_mask: Optional[torch.Tensor] = None,
        trained_steps: int = 4,
    ) -> torch.Tensor:
        step_vec = self.step_emb.weight[min(step_idx, trained_steps - 1)].view(1, 1, -1)
        h = self.anchor_fuse(torch.cat([z, x_anchor], dim=-1)) + step_vec
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)
        h = self.mamba(h)
        h = self.tconv(h, valid_mask=valid_mask)
        h = self.attn(h, key_padding_mask=valid_mask)
        u, v = self.ffn_in(self.ffn_norm(h)).chunk(2, dim=-1)
        h = h + self.drop(self.ffn_out(F.silu(u) * v))
        out = z + self.step_gate.view(1, 1, -1) * h
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(out.dtype)
        return out


class RegionHolisticEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 192,
        num_heads: int = 6,
        d_state: int = 16,
        chunk_size: int = 16,
        default_steps: int = 4,
        max_steps: int = 8,
        downsample_stride: int = 2,
        dropout: float = 0.1,
        has_v3_buffers: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.default_steps = default_steps
        self.downsample_stride = downsample_stride
        self.has_v3_buffers = has_v3_buffers
        if has_v3_buffers:
            self.register_buffer("mu", torch.zeros(TOTAL_HOLISTIC_DIM))
            self.register_buffer("sd", torch.ones(TOTAL_HOLISTIC_DIM))
            self.mask_token = nn.Parameter(torch.zeros(d_model))
        d_reg = d_model // 4
        self.lh_stem = nn.Sequential(nn.Linear(REGION_RAW_DIMS["lh"], d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.rh_stem = nn.Sequential(nn.Linear(REGION_RAW_DIMS["rh"], d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.body_stem = nn.Sequential(nn.Linear(REGION_RAW_DIMS["body"], d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.face_stem = nn.Sequential(nn.Linear(REGION_RAW_DIMS["face"], d_reg), nn.LayerNorm(d_reg), nn.SiLU())
        self.temporal_stem = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=downsample_stride, padding=2), nn.GELU()
        )
        self.stem_norm = nn.LayerNorm(d_model)
        self.core = RecursiveMambaConformerCore(
            d_model=d_model, num_heads=num_heads, d_state=d_state, chunk_size=chunk_size, max_steps=max_steps, dropout=dropout
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x_348: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.has_v3_buffers:
            x_348 = (x_348 - self.mu) / self.sd.clamp(min=1e-3)
        i1 = REGION_RAW_DIMS["lh"]
        i2 = i1 + REGION_RAW_DIMS["rh"]
        i3 = i2 + REGION_RAW_DIMS["body"]
        h = torch.cat(
            [
                self.lh_stem(x_348[..., :i1]),
                self.rh_stem(x_348[..., i1:i2]),
                self.body_stem(x_348[..., i2:i3]),
                self.face_stem(x_348[..., i3:]),
            ],
            dim=-1,
        )
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).to(h.dtype)

        x_stem = self.stem_norm(self.temporal_stem(h.transpose(1, 2)).transpose(1, 2))
        enc_mask = None
        if valid_mask is not None:
            m_ds = F.max_pool1d(valid_mask.float().unsqueeze(1), kernel_size=5, stride=self.downsample_stride, padding=2)
            enc_mask = m_ds.squeeze(1)[:, : x_stem.shape[1]] > 0.5
            x_stem = x_stem * enc_mask.unsqueeze(-1).to(x_stem.dtype)

        K = self.default_steps if num_steps is None else int(num_steps)
        z = x_stem
        for k in range(K):
            z = self.core.forward_step(z, x_stem, step_idx=k, valid_mask=enc_mask)
        final_z = self.out_norm(z)
        return final_z, enc_mask


class RecursiveSignMambaTranslator(nn.Module):
    def __init__(
        self,
        ctc_vocab_size: int,
        t5_name: str = "t5-small",
        d_model: int = 192,
        num_heads: int = 6,
        default_steps: int = 4,
        downsample_stride: int = 2,
        has_v3_buffers: bool = False,
        uses_gloss_prompt: bool = False,
    ):
        super().__init__()
        self.uses_gloss_prompt = uses_gloss_prompt
        self.encoder = RegionHolisticEncoder(
            d_model=d_model,
            num_heads=num_heads,
            default_steps=default_steps,
            downsample_stride=downsample_stride,
            dropout=0.1,
            has_v3_buffers=has_v3_buffers,
        )
        self.ctc_head = nn.Linear(d_model, ctc_vocab_size)
        self.bow_head = nn.Linear(d_model, ctc_vocab_size)
        self.t5 = T5ForConditionalGeneration(T5Config.from_pretrained(t5_name))
        d_t5 = self.t5.config.d_model
        self.pose_to_t5 = nn.Sequential(
            nn.Linear(d_model, d_t5), nn.LayerNorm(d_t5), nn.GELU(), nn.Linear(d_t5, d_t5)
        )

    def _masked_pool(self, z: torch.Tensor, enc_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if enc_mask is None:
            return z.mean(dim=1)
        m = enc_mask.unsqueeze(-1).to(z.dtype)
        return (z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    @torch.inference_mode()
    def generate_text(
        self,
        x_348: torch.Tensor,
        valid_mask: torch.Tensor,
        num_steps: int = 4,
        max_new_tokens: int = 48,
        num_beams: int = 3,
        tokenizer=None,
        idx_to_gloss: Optional[Dict[int, str]] = None,
    ):
        final_z, enc_mask = self.encoder(x_348, valid_mask=valid_mask, num_steps=num_steps)
        t5_embeds = self.pose_to_t5(final_z)
        t5_mask = enc_mask.long() if enc_mask is not None else torch.ones(t5_embeds.shape[:2], device=x_348.device, dtype=torch.long)
        bow_logits = self.bow_head(self._masked_pool(final_z, enc_mask))
        ctc_logits = self.ctc_head(final_z)
        if self.uses_gloss_prompt and tokenizer is not None and idx_to_gloss is not None:
            enc_lens = enc_mask.sum(dim=-1).long() if enc_mask is not None else None
            prompts = build_gloss_prompt_strings(bow_logits, ctc_logits, enc_lens, idx_to_gloss)
            tok = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=24)
            p_ids = tok["input_ids"].to(x_348.device)
            p_mask = tok["attention_mask"].to(x_348.device).long()
            p_emb = self.t5.get_input_embeddings()(p_ids).to(t5_embeds.dtype)
            t5_embeds = torch.cat([p_emb, t5_embeds], dim=1)
            t5_mask = torch.cat([p_mask, t5_mask], dim=1)
        out_ids = self.t5.generate(
            inputs_embeds=t5_embeds,
            attention_mask=t5_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            repetition_penalty=1.20,
            early_stopping=True,
        )
        return out_ids, ctc_logits, bow_logits, enc_mask


def build_gloss_prompt_strings(
    bow_logits: torch.Tensor,
    ctc_logits: torch.Tensor,
    enc_lengths: Optional[torch.Tensor],
    idx_to_gloss: Dict[int, str],
    max_bow: int = 6,
    max_ctc: int = 6,
) -> List[str]:
    """Builds concise text-token gloss anchors from BoW and CTC predictions for T5 grounding."""
    ctc_ids_batch = ctc_greedy_decode(ctc_logits, lengths=enc_lengths, blank_id=0)
    probs_batch = torch.sigmoid(bow_logits).detach().cpu()
    if probs_batch.shape[-1] > 2:
        probs_batch[:, :2] = 0.0
    prompts = []
    for b in range(probs_batch.shape[0]):
        seen = set()
        tokens = []
        for idx in ctc_ids_batch[b]:
            if idx > 1:
                g = idx_to_gloss.get(int(idx), "")
                if g and g not in seen and g != "<unk>":
                    seen.add(g)
                    tokens.append(g)
                if len(tokens) >= max_ctc:
                    break
        vals, idxs = torch.topk(probs_batch[b], k=min(max_bow + 2, probs_batch.shape[-1]))
        for v, idx in zip(vals.tolist(), idxs.tolist()):
            if idx <= 1 or (v < 0.28 and len(tokens) >= 4):
                continue
            g = idx_to_gloss.get(int(idx), "")
            if g and g not in seen and g != "<unk>":
                seen.add(g)
                tokens.append(g)
            if len(tokens) >= max_bow + 2:
                break
        prompts.append("translate ASL signs: " + (" ".join(tokens) if tokens else "unknown") + " | ")
    return prompts


def ctc_greedy_decode(logits: torch.Tensor, lengths: Optional[torch.Tensor] = None, blank_id: int = 0) -> List[List[int]]:
    preds = logits.argmax(dim=-1).detach().cpu().tolist()
    lens = lengths.detach().cpu().tolist() if lengths is not None else [len(p) for p in preds]
    decoded = []
    for seq, L in zip(preds, lens):
        out, prev = [], None
        for tok in seq[:L]:
            if tok != blank_id and tok != prev:
                out.append(int(tok))
            prev = tok
        decoded.append(out)
    return decoded


class ContinuousASLTranslatorEngine:
    """
    Production Continuous ASL Translation wrapper supporting full T5 sentence generation
    plus pseudo-gloss CTC + order-invariant Semantic Sign-Bag (`bow_head`) output.
    """

    def __init__(self, checkpoint_path: Optional[Path] = None, enable_t5: bool = True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if checkpoint_path is None:
            checkpoint_path = DEFAULT_CONT_TRANSLATOR_CKPT if (enable_t5 and DEFAULT_CONT_TRANSLATOR_CKPT.exists()) else DEFAULT_CONT_CTC_CKPT
        self.checkpoint_path = Path(checkpoint_path)

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.gloss_vocab: Dict[str, int] = dict(ckpt["gloss_vocab"])
        self.idx_to_gloss: Dict[int, str] = {int(v): str(k) for k, v in self.gloss_vocab.items()}
        self.d_model = int(ckpt.get("d_model", 192))
        self.num_heads = int(ckpt.get("num_heads", 8 if self.d_model == 256 else 6))
        self.has_v3_buffers = "mu" in ckpt.get("encoder_state_dict", {})
        self.default_steps = int(ckpt.get("default_steps", 4))
        self.stride = int(ckpt.get("downsample_stride", 2))
        self.uses_gloss_prompt = bool(ckpt.get("uses_gloss_prompt", False))
        self.has_t5 = enable_t5 and ("t5_state_dict" in ckpt) and ("pose_to_t5_state_dict" in ckpt)
        self.t5_name = ckpt.get("t5_name", "t5-small")

        if self.has_t5:
            self.tokenizer = AutoTokenizer.from_pretrained(self.t5_name)
            self.model = RecursiveSignMambaTranslator(
                ctc_vocab_size=len(self.gloss_vocab),
                t5_name=self.t5_name,
                d_model=self.d_model,
                num_heads=self.num_heads,
                default_steps=self.default_steps,
                downsample_stride=self.stride,
                has_v3_buffers=self.has_v3_buffers,
                uses_gloss_prompt=self.uses_gloss_prompt,
            )
            self.model.encoder.load_state_dict(ckpt["encoder_state_dict"], strict=True)
            self.model.ctc_head.load_state_dict(ckpt["ctc_head_state_dict"], strict=True)
            if "bow_head_state_dict" in ckpt:
                self.model.bow_head.load_state_dict(ckpt["bow_head_state_dict"], strict=True)
            self.model.pose_to_t5.load_state_dict(ckpt["pose_to_t5_state_dict"], strict=True)
            self.model.t5.load_state_dict(ckpt["t5_state_dict"], strict=True)
            self.model.to(self.device).eval()
        else:
            self.tokenizer = None
            self.encoder = RegionHolisticEncoder(
                d_model=self.d_model,
                num_heads=self.num_heads,
                default_steps=self.default_steps,
                downsample_stride=self.stride,
                has_v3_buffers=self.has_v3_buffers,
            )
            self.ctc_head = nn.Linear(self.d_model, len(self.gloss_vocab))
            self.bow_head = nn.Linear(self.d_model, len(self.gloss_vocab)) if "bow_head_state_dict" in ckpt else None
            self.encoder.load_state_dict(ckpt["encoder_state_dict"], strict=True)
            self.ctc_head.load_state_dict(ckpt["ctc_head_state_dict"], strict=True)
            if self.bow_head is not None:
                self.bow_head.load_state_dict(ckpt["bow_head_state_dict"], strict=True)
            self.encoder.to(self.device).eval()
            self.ctc_head.to(self.device).eval()
            if self.bow_head is not None:
                self.bow_head.to(self.device).eval()

        self.meta = {
            "checkpoint": self.checkpoint_path.name,
            "arch": ckpt.get("arch", "RecursiveSignMambaTranslator"),
            "epoch": int(ckpt.get("epoch", 0)),
            "vocab_size": len(self.gloss_vocab),
            "d_model": self.d_model,
            "default_steps": self.default_steps,
            "t5_enabled": self.has_t5,
            "t5_name": self.t5_name if self.has_t5 else None,
            "uses_gloss_prompt": self.uses_gloss_prompt,
            "device": str(self.device),
            "val_metrics": ckpt.get("val_metrics", {}),
        }

    def _prepare_holistic_tensors(
        self,
        pose: Optional[np.ndarray],
        lhand: Optional[np.ndarray],
        rhand: Optional[np.ndarray],
        face: Optional[np.ndarray],
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        feats = extract_holistic_region_features(pose, lhand, rhand, face, max_frames=192)
        T = feats.shape[0]
        if T % 2 != 0:
            feats = np.pad(feats, ((0, 1), (0, 0)), mode="edge")
        x = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        valid_mask = torch.zeros((1, feats.shape[0]), dtype=torch.bool, device=self.device)
        valid_mask[0, :T] = True
        return x, valid_mask, T

    def _decode_heads(self, ctc_logits: torch.Tensor, bow_logits: Optional[torch.Tensor], enc_mask: Optional[torch.Tensor]) -> Tuple[List[str], List[dict]]:
        enc_lens = enc_mask.sum(dim=-1).long() if enc_mask is not None else torch.tensor([ctc_logits.shape[1]], device=self.device)
        tok_ids = ctc_greedy_decode(ctc_logits, lengths=enc_lens, blank_id=0)[0]
        ctc_glosses = [self.idx_to_gloss.get(i, "<unk>") for i in tok_ids if i > 1]
        top_signs = []
        if bow_logits is not None:
            probs = torch.sigmoid(bow_logits[0]).clone()
            probs[:2] = 0.0
            vals, idxs = torch.topk(probs, k=min(8, probs.shape[0]))
            top_signs = [
                {"gloss": self.idx_to_gloss.get(int(i), "<unk>"), "prob": round(float(v), 4)}
                for v, i in zip(vals.tolist(), idxs.tolist())
            ]
        return ctc_glosses, top_signs

    @torch.inference_mode()
    def predict_streaming_glosses(
        self,
        pose: Optional[np.ndarray],
        lhand: Optional[np.ndarray],
        rhand: Optional[np.ndarray],
        face: Optional[np.ndarray],
        num_steps: int = 2,
    ) -> dict:
        """Fast encoder+CTC+BoW preview without T5 decoding for live continuous streaming."""
        t0 = time.perf_counter()
        x, valid_mask, T = self._prepare_holistic_tensors(pose, lhand, rhand, face)
        enc = self.model.encoder if self.has_t5 else self.encoder
        ctc_head = self.model.ctc_head if self.has_t5 else self.ctc_head
        bow_head = self.model.bow_head if self.has_t5 else self.bow_head

        final_z, enc_mask = enc(x, valid_mask=valid_mask, num_steps=int(num_steps))
        ctc_logits = ctc_head(final_z)
        bow_logits = None
        if bow_head is not None:
            m = enc_mask.unsqueeze(-1).to(final_z.dtype)
            pooled = (final_z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            bow_logits = bow_head(pooled)
        ctc_glosses, top_signs = self._decode_heads(ctc_logits, bow_logits, enc_mask)
        preview = " ".join(ctc_glosses[:8]) or " ".join(s["gloss"] for s in top_signs[:4])
        return {
            "ctc_glosses": ctc_glosses,
            "top_signs": top_signs,
            "gloss_preview": preview or "SIGNING...",
            "frames": T,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.inference_mode()
    def translate_arrays(
        self,
        pose: Optional[np.ndarray],
        lhand: Optional[np.ndarray],
        rhand: Optional[np.ndarray],
        face: Optional[np.ndarray],
        num_steps: Optional[int] = None,
        num_beams: int = 3,
    ) -> dict:
        t0 = time.perf_counter()
        x, valid_mask, T = self._prepare_holistic_tensors(pose, lhand, rhand, face)
        k_steps = int(num_steps or self.default_steps)

        if self.has_t5:
            out_ids, ctc_logits, bow_logits, enc_mask = self.model.generate_text(
                x,
                valid_mask,
                num_steps=k_steps,
                max_new_tokens=48,
                num_beams=num_beams,
                tokenizer=self.tokenizer,
                idx_to_gloss=self.idx_to_gloss,
            )
            sentence = self.tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
        else:
            final_z, enc_mask = self.encoder(x, valid_mask=valid_mask, num_steps=k_steps)
            ctc_logits = self.ctc_head(final_z)
            bow_logits = None
            if self.bow_head is not None:
                m = enc_mask.unsqueeze(-1).to(final_z.dtype)
                pooled = (final_z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
                bow_logits = self.bow_head(pooled)
            sentence = ""

        ctc_glosses, top_signs = self._decode_heads(ctc_logits, bow_logits, enc_mask)

        if not sentence:
            sentence = " ".join(ctc_glosses) if ctc_glosses else " ".join(s["gloss"] for s in top_signs[:4])

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "english": sentence,
            "ctc_glosses": ctc_glosses,
            "top_signs": top_signs,
            "frames": T,
            "steps": k_steps,
            "latency_ms": round(latency_ms, 2),
        }
