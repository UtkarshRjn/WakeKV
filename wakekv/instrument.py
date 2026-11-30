"""Instrumented greedy decoding with per-step, per-head attention logging.

Logs, for every decode step and every (layer, query-head):
- top-k attended positions and their attention weights
- continuous needle score (2602.11162 Eq. 2: needle mass / non-sink,
  non-local mass) when a needle span is given
- binary copy-paste score (2602.11162 Eq. 1: argmax position inside the
  needle AND the attended token equals the generated token)

Memory design: the model must run with ``attn_implementation="eager"`` so
attention weights are materialized, but we never accumulate full rows —
each step's [L, H, ctx] tensor is reduced to top-k + scalars immediately.
Prefill runs WITHOUT attention output (the full [T, T] map would not fit);
the last prompt token's forward doubles as the step-0 / prefill-baseline
attention row.

Quest detector inputs (optional, opt-in via ``record_detector_inputs``):
- post-RoPE query vectors per step (``query.npy``)
- compact causal page extrema shared across GQA query heads:
  completed pages once (``kmin_done.npz``) plus open-page history
  (``kmin_open.npy`` ``[S,L,H_kv,D]``). Host memory is
  ``O(L·H_kv·P·d + S·L·H_kv·d)``, not ``O(S·L·H_q·P·d)``.
  Prefer short trajectories for Quest; disable on long CoT.
"""

from __future__ import annotations

import importlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


@dataclass
class RunLog:
    """Arrays are [steps, layers, heads, ...]; step 0 = last prompt token."""

    topk_idx: np.ndarray  # int32 [S, L, H, K], padded with -1
    topk_val: np.ndarray  # float16 [S, L, H, K]
    ctx_len: np.ndarray  # int32 [S] — attention-row length at each step
    needle_score: np.ndarray | None  # float32 [S, L, H]
    copy_paste: np.ndarray | None  # bool [S, L, H]
    page_max: np.ndarray | None = None  # float16 [S, L, H, P], 0 past ctx
    # Optional Phase-3 detector fields (large; written beside log.npz).
    query: np.ndarray | None = None  # float16 [S, L, H, D] post-RoPE
    gen_token_ids: list[int] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    # Compact causal extrema (completed pages once + open-page history).
    compact_extrema: CompactKeyExtrema | None = None

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {
            "topk_idx": self.topk_idx,
            "topk_val": self.topk_val,
            "ctx_len": self.ctx_len,
            "gen_token_ids": np.array(self.gen_token_ids, dtype=np.int64),
        }
        if self.needle_score is not None:
            arrays["needle_score"] = self.needle_score
            arrays["copy_paste"] = self.copy_paste
        if self.page_max is not None:
            arrays["page_max"] = self.page_max
        np.savez_compressed(out / "log.npz", **arrays)
        if self.query is not None:
            np.save(out / "query.npy", self.query)
            self.meta["has_query"] = True
        if self.compact_extrema is not None:
            self.compact_extrema.save(out)
            self.meta["has_key_extrema"] = True
            self.meta["key_extrema_layout"] = "completed_plus_open"
            self.meta["key_extrema_note"] = (
                "Completed pages stored once per KV head; open page is [S,L,H_kv,D]. "
                "Not O(S·L·H_q·P·d) padded history."
            )
        (out / "meta.json").write_text(json.dumps(self.meta, indent=2))
        return out


def page_key_extrema(keys: np.ndarray, page_size: int) -> tuple[np.ndarray, np.ndarray]:
    """``keys`` [T, D] → dense ``kmin``/``kmax`` [n_pages, D].

    Uses only the provided prefix of keys (caller must pass ``keys[:ctx]``).
    """
    t, d = keys.shape
    n_pages = (t + page_size - 1) // page_size
    kmin = np.full((n_pages, d), np.inf, dtype=np.float32)
    kmax = np.full((n_pages, d), -np.inf, dtype=np.float32)
    for p in range(n_pages):
        chunk = keys[p * page_size : min(t, (p + 1) * page_size)]
        kmin[p] = chunk.min(axis=0)
        kmax[p] = chunk.max(axis=0)
    return kmin, kmax


def find_token_span(tokenizer, full_text: str, substring: str) -> tuple[int, int]:
    """Locate ``substring`` in ``full_text`` as a [start, end) token span."""
    char_start = full_text.index(substring)
    char_end = char_start + len(substring)
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
    tok_start = tok_end = None
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        if s == e:  # special token
            continue
        if tok_start is None and e > char_start:
            tok_start = i
        if s < char_end:
            tok_end = i + 1
    if tok_start is None or tok_end is None:
        raise ValueError("substring not found at token level")
    return tok_start, tok_end


def chunked_prefill(base, input_ids: torch.Tensor, chunk_size: int = 512):
    """Prefill every token except the last, one chunk at a time.

    Eager attention materializes the score matrix. A single forward of a
    65,536-token prompt asks for hundreds of gigabytes. Chunks keep each
    score matrix at ``heads × chunk × cache`` instead of ``heads × T × T``.
    Returns the KV cache. The KV itself may still not fit.
    """
    from transformers.cache_utils import DynamicCache

    past = None
    body = input_ids[:, :-1]
    pos = 0
    n = body.shape[1]
    while pos < n:
        end = min(n, pos + chunk_size)
        out = base(body[:, pos:end], past_key_values=past, use_cache=True)
        past = out.past_key_values
        # Normalize legacy tuple caches so callers can clone consistently.
        if isinstance(past, tuple) and hasattr(DynamicCache, "from_legacy_cache"):
            past = DynamicCache.from_legacy_cache(past)
        pos = end
    return past


def page_max_from_row(att: torch.Tensor, page_size: int) -> torch.Tensor:
    """Max attention in each page. ``att`` is [L, H, ctx]."""
    ctx = att.shape[-1]
    n_pages = (ctx + page_size - 1) // page_size
    pad = n_pages * page_size - ctx
    if pad:
        att = torch.nn.functional.pad(att, (0, pad))
    return att.view(*att.shape[:-1], n_pages, page_size).amax(dim=-1)


def _iter_decoder_layers(model):
    """Yield decoder layers for Llama / Mistral / Qwen-style HF models."""
    base = getattr(model, "model", model)
    if hasattr(base, "layers"):
        return list(base.layers)
    if hasattr(base, "decoder") and hasattr(base.decoder, "layers"):
        return list(base.decoder.layers)
    raise AttributeError("cannot find decoder layers on model")


def _keys_from_past(past, layer: int) -> torch.Tensor:
    """Return keys [n_kv_heads, seq, head_dim] for ``layer``."""
    if hasattr(past, "key_cache") and past.key_cache:
        k = past.key_cache[layer]
    elif hasattr(past, "layers"):
        layer_cache = past.layers[layer]
        k = layer_cache.keys if hasattr(layer_cache, "keys") else layer_cache[0]
    else:
        k = past[layer][0]
    # [B, n_kv, seq, d] → [n_kv, seq, d]
    return k[0]


def verify_query_key_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    att: torch.Tensor,
    n_q_heads: int,
    n_kv_heads: int,
    *,
    rtol: float = 5e-2,
    atol: float = 5e-3,
) -> None:
    """Check that post-RoPE ``q``/``k`` reproduce the model's attention row.

    ``q`` is [H_q, D], ``k`` is [H_kv, T, D], ``att`` is [H_q, T] (softmax weights).
    Raises ``RuntimeError`` on mismatch — never silently accepts incompatible vectors.
    """
    if q.shape[0] != n_q_heads or att.shape[0] != n_q_heads:
        raise RuntimeError(
            f"query/attention head mismatch: q={tuple(q.shape)} att={tuple(att.shape)} "
            f"n_q={n_q_heads}"
        )
    if k.shape[0] != n_kv_heads:
        raise RuntimeError(f"key head mismatch: k={tuple(k.shape)} n_kv={n_kv_heads}")
    if att.shape[-1] != k.shape[1]:
        raise RuntimeError(
            f"seq length mismatch: att T={att.shape[-1]} key T={k.shape[1]}"
        )
    group = n_q_heads // n_kv_heads
    scale = 1.0 / math.sqrt(q.shape[-1])
    qf = q.float()
    kf = k.float()
    af = att.float()
    for h in range(n_q_heads):
        kv = h // group
        scores = torch.matmul(qf[h], kf[kv].T) * scale
        probs = torch.softmax(scores, dim=-1)
        if not torch.allclose(probs, af[h], rtol=rtol, atol=atol):
            err = (probs - af[h]).abs().max().item()
            raise RuntimeError(
                f"post-RoPE q·k does not match model attention at head {h} "
                f"(max abs err={err:.4g}). Captured queries are not compatible "
                f"with cached keys — refusing to record detector inputs."
            )


@dataclass
class CompactKeyExtrema:
    """Causal page extrema without O(S·L·H_q·P·d) host materialization.

    Storage:
    - completed pages once, keyed by physical KV head (GQA-shared)
    - open (growing) page extrema only, shape ``[S, L, H_kv, D]``

    Host memory is ``O(L·H_kv·P·d + S·L·H_kv·d)``, not ``O(S·L·H_q·P·d)``.
    """

    page_size: int
    n_layers: int
    n_kv_heads: int
    head_dim: int
    # done_kmin[layer][kv][page] = [D]
    done_kmin: list[list[dict[int, np.ndarray]]] = field(default_factory=list)
    done_kmax: list[list[dict[int, np.ndarray]]] = field(default_factory=list)
    open_kmin: list[np.ndarray] = field(default_factory=list)  # each [L, H_kv, D]
    open_kmax: list[np.ndarray] = field(default_factory=list)
    open_page: list[int] = field(default_factory=list)  # -1 if ctx % page_size == 0

    @classmethod
    def create(
        cls, page_size: int, n_layers: int, n_kv_heads: int, head_dim: int
    ) -> CompactKeyExtrema:
        return cls(
            page_size=page_size,
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            done_kmin=[[{} for _ in range(n_kv_heads)] for _ in range(n_layers)],
            done_kmax=[[{} for _ in range(n_kv_heads)] for _ in range(n_layers)],
        )

    def observe(self, past, ctx: int) -> None:
        """Record extrema from ``keys[:, :ctx]`` only (no future tokens)."""
        ps = self.page_size
        n_complete = ctx // ps
        open_p = -1 if ctx % ps == 0 else n_complete
        open_min = np.full(
            (self.n_layers, self.n_kv_heads, self.head_dim), np.nan, dtype=np.float32
        )
        open_max = np.full_like(open_min, np.nan)
        for layer in range(self.n_layers):
            keys = _keys_from_past(past, layer).float().cpu().numpy()
            if keys.shape[1] < ctx:
                raise RuntimeError(
                    f"key cache shorter than ctx: layer={layer} T={keys.shape[1]} ctx={ctx}"
                )
            for kv in range(self.n_kv_heads):
                kmin, kmax = page_key_extrema(keys[kv, :ctx], ps)
                for p in range(n_complete):
                    if p not in self.done_kmin[layer][kv]:
                        self.done_kmin[layer][kv][p] = kmin[p].astype(np.float32, copy=True)
                        self.done_kmax[layer][kv][p] = kmax[p].astype(np.float32, copy=True)
                if open_p >= 0:
                    open_min[layer, kv] = kmin[open_p]
                    open_max[layer, kv] = kmax[open_p]
        self.open_kmin.append(open_min)
        self.open_kmax.append(open_max)
        self.open_page.append(open_p)

    def save(self, out: Path) -> None:
        p_max = 0
        for layer in self.done_kmin:
            for kv_map in layer:
                if kv_map:
                    p_max = max(p_max, max(kv_map) + 1)
        done_min: dict[str, np.ndarray] = {}
        done_max: dict[str, np.ndarray] = {}
        for layer in range(self.n_layers):
            for kv in range(self.n_kv_heads):
                key = f"l{layer}_kv{kv}"
                km = np.full((p_max, self.head_dim), np.nan, dtype=np.float32)
                kx = np.full((p_max, self.head_dim), np.nan, dtype=np.float32)
                for p, vec in self.done_kmin[layer][kv].items():
                    km[p] = vec
                    kx[p] = self.done_kmax[layer][kv][p]
                done_min[key] = km
                done_max[key] = kx
        np.savez_compressed(out / "kmin_done.npz", **done_min)
        np.savez_compressed(out / "kmax_done.npz", **done_max)
        np.save(out / "kmin_open.npy", np.stack(self.open_kmin))
        np.save(out / "kmax_open.npy", np.stack(self.open_kmax))
        np.save(out / "open_page.npy", np.array(self.open_page, dtype=np.int32))
        # Compatibility aliases so older tooling sees extrema are present.
        # Prefer completed_plus_open files; do not write O(S·P·D) kmin.npz.


def load_compact_key_extrema(run_dir: Path) -> dict:
    """Load compact extrema into host arrays once (no per-access decompress)."""
    run_dir = Path(run_dir)
    required = (
        "kmin_done.npz",
        "kmax_done.npz",
        "kmin_open.npy",
        "kmax_open.npy",
        "open_page.npy",
    )
    if not all((run_dir / f).exists() for f in required):
        return {}
    done_min_f = np.load(run_dir / "kmin_done.npz")
    done_max_f = np.load(run_dir / "kmax_done.npz")
    # Materialize once — NpzFile would re-decompress on every key access.
    done_min = {k: done_min_f[k] for k in done_min_f.files}
    done_max = {k: done_max_f[k] for k in done_max_f.files}
    done_min_f.close()
    done_max_f.close()
    return {
        "layout": "completed_plus_open",
        "done_min": done_min,
        "done_max": done_max,
        "open_min": np.load(run_dir / "kmin_open.npy"),
        "open_max": np.load(run_dir / "kmax_open.npy"),
        "open_page": np.load(run_dir / "open_page.npy"),
    }


def lookup_page_extrema(
    compact: dict,
    t: int,
    layer: int,
    kv_head: int,
    page: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Causal (kmin, kmax) for one page at step ``t``, or None if unavailable."""
    key = f"l{layer}_kv{kv_head}"
    open_p = int(compact["open_page"][t])
    if page == open_p:
        km = compact["open_min"][t, layer, kv_head]
        kx = compact["open_max"][t, layer, kv_head]
        if not (np.isfinite(km).all() and np.isfinite(kx).all()):
            return None
        return km, kx
    done_min = compact["done_min"].get(key)
    done_max = compact["done_max"].get(key)
    if done_min is None or page >= done_min.shape[0]:
        return None
    km = done_min[page]
    kx = done_max[page]
    if not (np.isfinite(km).all() and np.isfinite(kx).all()):
        return None
    return km, kx


class _PostRopeQueryCapture:
    """Capture query states after RoPE via ``apply_rotary_pos_emb`` patches.

    Hooks ``q_proj`` alone are insufficient: cached keys are post-RoPE, so
    unrotated queries yield invalid Quest scores. Silent fallback is forbidden.
    """

    def __init__(self, model) -> None:
        self.captured: dict[int, torch.Tensor] = {}
        self._layer_stack: list[int] = []
        self._pre_handles: list[Any] = []
        self._patched: list[tuple[Any, str, Callable]] = []
        self._install(model)

    def _install(self, model) -> None:
        layers = _iter_decoder_layers(model)
        modules: dict[int, Any] = {}
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            mod = importlib.import_module(attn.__class__.__module__)
            if not hasattr(mod, "apply_rotary_pos_emb"):
                raise RuntimeError(
                    f"{attn.__class__.__module__} has no apply_rotary_pos_emb; "
                    "cannot capture post-RoPE queries for Quest. Use "
                    "attn_implementation='eager' on a Llama/Mistral/Qwen-style model."
                )
            modules[id(mod)] = mod

            def _pre(li: int):
                def hook(_m, _args, *_rest):
                    self._layer_stack.append(li)

                return hook

            def _post(li: int):
                def hook(_m, _args, _output):
                    if self._layer_stack and self._layer_stack[-1] == li:
                        self._layer_stack.pop()

                return hook

            self._pre_handles.append(layer.register_forward_pre_hook(_pre(i)))
            self._pre_handles.append(layer.register_forward_hook(_post(i)))

        if not modules:
            raise RuntimeError("no decoder layers found for post-RoPE query capture")

        capture = self

        for mod in modules.values():
            orig = mod.apply_rotary_pos_emb

            def _make(original: Callable):
                def patched(q, k, *args, **kwargs):
                    q_out, k_out = original(q, k, *args, **kwargs)
                    if capture._layer_stack:
                        li = capture._layer_stack[-1]
                        # q_out: [B, H, T, D] — last query position
                        capture.captured[li] = q_out[0, :, -1, :].detach()
                    return q_out, k_out

                return patched

            mod.apply_rotary_pos_emb = _make(orig)
            self._patched.append((mod, "apply_rotary_pos_emb", orig))

    def clear(self) -> None:
        self.captured.clear()
        self._layer_stack.clear()

    def queries_numpy(self, n_layers: int, n_heads: int, head_dim: int) -> np.ndarray:
        out = np.zeros((n_layers, n_heads, head_dim), dtype=np.float16)
        missing = [i for i in range(n_layers) if i not in self.captured]
        if missing:
            raise RuntimeError(
                f"post-RoPE query missing for layers {missing[:8]}"
                f"{'...' if len(missing) > 8 else ''}; "
                "apply_rotary_pos_emb was not called (non-eager attn?)."
            )
        for i, q in self.captured.items():
            if q.shape != (n_heads, head_dim):
                raise RuntimeError(
                    f"layer {i}: expected query [{n_heads}, {head_dim}], got {tuple(q.shape)}"
                )
            out[i] = q.float().cpu().numpy().astype(np.float16)
        return out

    def close(self) -> None:
        for h in self._pre_handles:
            h.remove()
        for mod, name, orig in self._patched:
            setattr(mod, name, orig)
        self._pre_handles.clear()
        self._patched.clear()


@torch.no_grad()
def run_instrumented_generation(
    model,
    tokenizer,
    prompt_text: str,
    needle_substring: str | None = None,
    max_new_tokens: int = 256,
    topk: int = 64,
    sink_tokens: int = 4,
    local_window: int = 32,
    meta: dict | None = None,
    prefill_chunk: int = 512,
    page_size: int = 0,
    record_detector_inputs: bool | None = None,
) -> RunLog:
    """Greedy decode with top-k attention logging.

    When ``page_size > 0``, also logs ``page_max``. When
    ``record_detector_inputs`` is true (default: same as ``page_size > 0``),
    writes post-RoPE queries and compact causal page key extrema
    (completed pages once + open-page history; shared across GQA).

    Detector logging is opt-in: default ``record_detector_inputs`` follows
    the caller. Prefer short trajectories for Quest; use
    ``--no-record-detector-inputs`` on long CoT runs.
    """
    if record_detector_inputs is None:
        record_detector_inputs = False
    if record_detector_inputs and page_size <= 0:
        raise ValueError("record_detector_inputs requires page_size > 0")

    device = next(model.parameters()).device
    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    prompt_len = input_ids.shape[1]

    needle_span = None
    if needle_substring is not None:
        needle_span = find_token_span(tokenizer, prompt_text, needle_substring)

    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)

    # Prefill everything except the last prompt token, no attention output.
    # Call the base model (no LM head) so we don't materialize full-sequence
    # logits — logits.float() over [seq, vocab] is a multi-GB peak on long
    # contexts and the prefill logits are unused (only the KV cache is kept).
    base = getattr(model, "model", model)
    past = chunked_prefill(base, input_ids, prefill_chunk)
    cur = input_ids[:, -1:]

    full_tokens: list[int] = input_ids[0].tolist()
    steps_idx, steps_val, steps_ctx = [], [], []
    steps_needle, steps_copy = [], []
    steps_page: list[np.ndarray] = []
    steps_query: list[np.ndarray] = []
    compact: CompactKeyExtrema | None = None
    gen_ids: list[int] = []
    eos_ids = set(
        cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
    )

    q_capture: _PostRopeQueryCapture | None = None
    if record_detector_inputs:
        q_capture = _PostRopeQueryCapture(model)
        compact = CompactKeyExtrema.create(page_size, n_layers, n_kv, head_dim)

    verify_every = os.environ.get("WAKEKV_VERIFY_QUEST", "").strip() in ("1", "true", "yes")
    verify_atol = float(os.environ.get("WAKEKV_VERIFY_QUEST_ATOL", "5e-3"))
    verify_rtol = float(os.environ.get("WAKEKV_VERIFY_QUEST_RTOL", "5e-2"))

    try:
        for step_i in range(max_new_tokens):
            if q_capture is not None:
                q_capture.clear()
            out = model(cur, past_key_values=past, use_cache=True, output_attentions=True)
            past = out.past_key_values
            # att: [L, H, ctx] for the single current query position
            att = torch.stack([a[0, :, 0, :] for a in out.attentions]).float()
            ctx = att.shape[-1]
            k = min(topk, ctx)
            val, idx = torch.topk(att, k, dim=-1)
            if k < topk:
                pad = topk - k
                idx = torch.nn.functional.pad(idx, (0, pad), value=-1)
                val = torch.nn.functional.pad(val, (0, pad), value=0.0)
            next_tok = int(out.logits[0, -1].argmax())

            steps_idx.append(idx.cpu().numpy().astype(np.int32))
            steps_val.append(val.cpu().numpy().astype(np.float16))
            steps_ctx.append(ctx)
            if page_size:
                steps_page.append(
                    page_max_from_row(att, page_size).cpu().numpy().astype(np.float16)
                )
            if q_capture is not None and compact is not None:
                # Verify against live float capture *before* float16 downcast —
                # fp16 round-trip alone can push softmax abs err above atol on
                # long contexts (seen ~2e-2 on Mistral-7B @ 8K).
                if step_i == 0 or verify_every:
                    for layer in range(n_layers):
                        if layer not in q_capture.captured:
                            raise RuntimeError(
                                f"post-RoPE query missing for layer {layer} during verify"
                            )
                        keys = _keys_from_past(past, layer)[:, :ctx, :]
                        verify_query_key_attention(
                            q_capture.captured[layer].float().cpu(),
                            keys.float().cpu(),
                            att[layer].cpu(),
                            n_heads,
                            n_kv,
                            rtol=verify_rtol,
                            atol=verify_atol,
                        )
                q_np = q_capture.queries_numpy(n_layers, n_heads, head_dim)
                steps_query.append(q_np)
                # Causal extrema: seal completed pages once; record open page only.
                compact.observe(past, ctx)

            if needle_span is not None:
                s, e = needle_span
                # Needle score = needle mass / non-sink, non-local mass
                # (2602.11162 Eq. 2). The sink/local exclusions must never remove
                # needle mass itself, or denom collapses when the needle overlaps
                # the local window — which happens for CoT (needle = the question
                # at the start) while the context is still short, blowing the ratio
                # past 1 (to ~1e5). Excluding the needle span from sink/local keeps
                # the ratio in [0, 1] and is a no-op for NIAH, where the needle is
                # disjoint from both regions.
                pos = torch.arange(ctx, device=att.device)
                needle_m = (pos >= s) & (pos < e)
                sink_m = (pos < min(sink_tokens, ctx)) & ~needle_m
                local_m = (pos >= max(0, ctx - local_window)) & ~needle_m
                needle_mass = att[..., needle_m].sum(-1)
                denom = (att.sum(-1) - att[..., sink_m].sum(-1)
                         - att[..., local_m].sum(-1)).clamp_min(1e-6)
                steps_needle.append((needle_mass / denom).cpu().numpy().astype(np.float32))
                argmax_pos = att.argmax(-1)  # [L, H]
                in_needle = (argmax_pos >= s) & (argmax_pos < e)
                tok_lookup = torch.tensor(full_tokens[:ctx], device=argmax_pos.device)
                attended_tok = tok_lookup[argmax_pos]
                steps_copy.append(
                    (in_needle & (attended_tok == next_tok)).cpu().numpy()
                )

            gen_ids.append(next_tok)
            full_tokens.append(next_tok)
            if next_tok in eos_ids:
                break
            cur = torch.tensor([[next_tok]], device=device)
    finally:
        if q_capture is not None:
            q_capture.close()

    query = np.stack(steps_query) if steps_query else None

    log_meta = {
        "prompt_len": prompt_len,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "head_dim": head_dim,
        "topk": topk,
        "sink_tokens": sink_tokens,
        "local_window": local_window,
        "needle_token_span": list(needle_span) if needle_span else None,
        "generated_text": tokenizer.decode(gen_ids),
        "page_size": page_size or None,
        "prefill_chunk": prefill_chunk,
        "record_detector_inputs": record_detector_inputs,
        "query_rope": "post_rope" if record_detector_inputs else None,
        "key_extrema_layout": "completed_plus_open" if compact is not None else None,
        **(meta or {}),
    }
    page_max = None
    if steps_page:
        width = max(p.shape[-1] for p in steps_page)
        padded = []
        for p in steps_page:
            if p.shape[-1] < width:
                p = np.pad(p, [(0, 0), (0, 0), (0, width - p.shape[-1])])
            padded.append(p)
        page_max = np.stack(padded)
    return RunLog(
        topk_idx=np.stack(steps_idx),
        topk_val=np.stack(steps_val),
        ctx_len=np.array(steps_ctx, dtype=np.int32),
        needle_score=np.stack(steps_needle) if steps_needle else None,
        copy_paste=np.stack(steps_copy) if steps_copy else None,
        page_max=page_max,
        query=query,
        compact_extrema=compact,
        gen_token_ids=gen_ids,
        meta=log_meta,
    )
