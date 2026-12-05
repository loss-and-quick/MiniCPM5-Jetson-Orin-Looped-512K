#!/usr/bin/env python3
"""
Binary format & utilities for MiniCPM5-15B-A2.5B Looped Transformer Adapters (.loopbin).

Designed for zero-dependency C++/CUDA loading inside tc-mb/llama.cpp-omni (src/models/minicpm5-moe.cpp)
and zero-mutation experimentation on 8 GB Jetson Orin Nano Super.

Architecture (inspired by GLM-5.4 2-pass middle-block looping, jasontitus/loopedqwen
WorkspaceEntry + CrossPassMixer, and Apple's LoopCD-Hidden):
  - Prelude: layers 0 .. loop_start - 1 (run once, frozen)
  - Core:    layers loop_start .. loop_end - 1 (run num_passes times; pass 0 frozen)
  - Coda:    layers loop_end .. 27 (run once, frozen)

On pass p >= 1 (p_idx = p - 1):
  1. WorkspaceEntry(anchor, s_prev):
       ns = RMSNorm(s_prev, norm_s)
       na = RMSNorm(anchor, norm_a)
       s_hat = ns * (rms(anchor) / rms(ns))
       delta = ([ns, na] @ entry_a) @ entry_b        # [2H -> R -> H]
       h_in  = anchor + gs[p_idx] * (s_hat - anchor) + gm[p_idx] * delta
  2. Per-core-layer CrossPassMixer(x, m_prev) (optional, enabled when rank_mix > 0):
       u = RMSNorm(m_prev, mix_norm[j])
       delta = (u @ mix_a[j]) @ mix_b[j]             # [H -> R_mix -> H]
       x_out = x * (1 + dk[p_idx, j]) + g_mix[p_idx, j] * delta
  3. Per-core-layer pass-conditioned MoE router bias delta (optional, [T-1, core_len, 160]):
       Allows Pass 2+ to steer routing toward distinct experts while keeping all 160 experts frozen.
  4. LoopCD-Hidden at core exit (when num_passes >= 2 and loopcd_omega != 0):
       h_ext = h_last + omega * (h_last - h_ref)     # ref = pass 0 ("first") or pass T-2 ("prev")
       h_out = h_ext * (rms(h_last) / rms(h_ext))    # RMS-matched to prevent drift

File layout (.loopbin):
  - 8 bytes: magic b"MCPMLOOP"
  - uint32:  version (= 1)
  - uint32:  header_json_len
  - bytes:   UTF-8 JSON metadata (hyperparams + tensor directory [{name, shape, offset_bytes, nbytes}])
  - padding to 64-byte boundary
  - raw float32 tensor payloads in directory order (little-endian IEEE-754)
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any
import numpy as np

MAGIC = b"MCPMLOOP"
VERSION = 1


@dataclass
class LoopAdapterConfig:
    hidden_size: int = 2048
    n_expert: int = 160
    loop_start: int = 10
    loop_end: int = 20          # exclusive: loops layers [10..19] (10 MoE layers)
    num_passes: int = 2         # T = 1 (identity), 2, 3
    rank_entry: int = 16        # WorkspaceEntry low-rank dim (0 = scalar/vector gs only)
    rank_mix: int = 0           # Per-layer CrossPassMixer rank (0 = disabled)
    loopcd_omega: float = 0.0   # LoopCD-Hidden extrapolation strength (e.g. 0.15..0.25)
    loopcd_ref: str = "prev"    # "prev" (T-2) or "first" (pass 0)
    early_exit_cos: float = 0.0 # If >0, skip extra pass when cos(h_anchor, h_pass0) >= threshold
    think_only: bool = False    # Optional gate: only loop during thinking tokens
    use_router_delta: bool = False
    notes: str = ""

    @property
    def core_len(self) -> int:
        return self.loop_end - self.loop_start


def create_identity_adapter(cfg: LoopAdapterConfig, gs_init: float = 0.0) -> tuple[LoopAdapterConfig, Dict[str, np.ndarray]]:
    """
    Create a Step-0 identity (or training-free ODE damped if gs_init > 0) adapter.
    When gs_init == 0.0 and loopcd_omega == 0.0, extra passes start strictly at identity.
    """
    H = cfg.hidden_size
    P = max(cfg.num_passes - 1, 1)
    C = cfg.core_len
    tensors: Dict[str, np.ndarray] = {
        "ws.norm_s": np.ones((H,), dtype=np.float32),
        "ws.norm_a": np.ones((H,), dtype=np.float32),
        "ws.gs": np.full((P, H), float(gs_init), dtype=np.float32),
        "ws.gm": np.zeros((P, H), dtype=np.float32),
    }
    if cfg.rank_entry > 0:
        rng = np.random.default_rng(42)
        # Small init for A, exact zero for B -> exact 0 delta at step 0
        tensors["ws.entry_a"] = (rng.standard_normal((2 * H, cfg.rank_entry)) * (1.0 / np.sqrt(2 * H))).astype(np.float32)
        tensors["ws.entry_b"] = np.zeros((cfg.rank_entry, H), dtype=np.float32)

    if cfg.rank_mix > 0:
        rng = np.random.default_rng(137)
        tensors["mix.norm"] = np.ones((C, H), dtype=np.float32)
        tensors["mix.dk"] = np.zeros((P, C, H), dtype=np.float32)
        tensors["mix.g"] = np.zeros((P, C, H), dtype=np.float32)
        tensors["mix.a"] = (rng.standard_normal((C, H, cfg.rank_mix)) * (1.0 / np.sqrt(H))).astype(np.float32)
        tensors["mix.b"] = np.zeros((C, cfg.rank_mix, H), dtype=np.float32)

    if cfg.use_router_delta:
        tensors["router.bias_delta"] = np.zeros((P, C, cfg.n_expert), dtype=np.float32)

    return cfg, tensors


def save_loop_adapter(path: str | Path, cfg: LoopAdapterConfig, tensors: Dict[str, np.ndarray]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    directory = []
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        directory.append({
            "name": name,
            "shape": list(a.shape),
            "offset": offset,
            "nbytes": len(raw),
        })
        blobs.append(raw)
        offset += len(raw)

    meta: Dict[str, Any] = {
        "config": asdict(cfg),
        "tensors": directory,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    # Align payload start to 64 bytes
    prefix_len = 8 + 4 + 4 + len(meta_bytes)
    pad = (64 - (prefix_len % 64)) % 64

    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION, len(meta_bytes)))
        f.write(meta_bytes)
        if pad:
            f.write(b"\x00" * pad)
        for b in blobs:
            f.write(b)

    return path


def load_loop_adapter(path: str | Path) -> tuple[LoopAdapterConfig, Dict[str, np.ndarray]]:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"Invalid magic {magic!r} in {path}")
        ver, meta_len = struct.unpack("<II", f.read(8))
        if ver != VERSION:
            raise ValueError(f"Unsupported version {ver}")
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        prefix_len = 16 + meta_len
        pad = (64 - (prefix_len % 64)) % 64
        if pad:
            f.seek(pad, 1)
        payload = f.read()

    cfg = LoopAdapterConfig(**meta["config"])
    tensors: Dict[str, np.ndarray] = {}
    for entry in meta["tensors"]:
        s = entry["offset"]
        e = s + entry["nbytes"]
        arr = np.frombuffer(payload[s:e], dtype=np.float32).reshape(entry["shape"]).copy()
        tensors[entry["name"]] = arr
    return cfg, tensors


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Create or inspect a MiniCPM5 .loopbin adapter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--out", required=True)
    p_init.add_argument("--loop-start", type=int, default=10)
    p_init.add_argument("--loop-end", type=int, default=20)
    p_init.add_argument("--passes", type=int, default=2)
    p_init.add_argument("--gs", type=float, default=0.0, help="Initial WorkspaceEntry state gate (0=identity, 0.1..0.4=training-free damped)")
    p_init.add_argument("--omega", type=float, default=0.0, help="LoopCD-Hidden omega")
    p_init.add_argument("--ref", choices=["prev", "first"], default="prev")
    p_init.add_argument("--rank-entry", type=int, default=16)
    p_init.add_argument("--rank-mix", type=int, default=0)
    p_init.add_argument("--router-delta", action="store_true")
    p_init.add_argument("--notes", default="")

    p_info = sub.add_parser("info")
    p_info.add_argument("path")

    args = ap.parse_args()
    if args.cmd == "init":
        cfg = LoopAdapterConfig(
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            num_passes=args.passes,
            rank_entry=args.rank_entry,
            rank_mix=args.rank_mix,
            loopcd_omega=args.omega,
            loopcd_ref=args.ref,
            use_router_delta=args.router_delta,
            notes=args.notes,
        )
        cfg, tensors = create_identity_adapter(cfg, gs_init=args.gs)
        out = save_loop_adapter(args.out, cfg, tensors)
        print(f"Saved {out} ({out.stat().st_size / 1e6:.3f} MB), tensors={list(tensors.keys())}")
    else:
        cfg, tensors = load_loop_adapter(args.path)
        print(json.dumps(asdict(cfg), indent=2))
        for k, v in tensors.items():
            print(f"  {k:22s} shape={list(v.shape)} min={v.min():.5f} max={v.max():.5f} l2={np.linalg.norm(v):.5f}")
