"""Run rngdetect with its correlation scan on an Apple GPU (Metal, through PyTorch).

    pip install torch
    python scripts/mps_scan.py screen FILES --out RUN --jobs 5 ...       # same options as `rngdetect`

Only the proposal step changes (`match.ordered._correlation_candidates`), with a threshold 0.1%
looser to allow for single precision; every candidate is still verified by the detector's own exact
code. The order-free, trend and paired passes stay on the CPU. RNG_MPS=0 turns it off, for comparisons.
Checked on three spreadsheets: hits identical to the CPU run (16, 0 and 2 hits).
"""
import math, os, sys
import numpy as np
import rngdetect.match.ordered as O

_C = {}


def _streams(index, ids, L):
    import torch
    key = (index.path.as_posix(), L, ids.tobytes())
    if key not in _C:
        _C.clear()
        S = np.asarray(index.streams[ids, :L], dtype=np.float64); nan = np.isnan(S); Z = np.nan_to_num(S)
        f = lambda a: torch.fft.rfft(torch.tensor(a.astype(np.float32), device="mps"), n=L)
        zero = np.zeros((len(Z), 1))
        _C[key] = dict(FZ=f(Z), FZ2=f(Z * Z), Fn=f(nan) if nan.any() else None, var={},
                       c1=np.concatenate([zero, np.cumsum(Z, 1)], 1), c2=np.concatenate([zero, np.cumsum(Z * Z, 1)], 1))
    return _C[key]


def _candidates(index, stream_ids, L, kernels, chunk, rows=64):
    import torch
    ids = np.asarray(stream_ids); out = []; r2 = (O.SCAN_R_MIN * 0.999) ** 2
    if len(ids) == 0: return out
    for c0 in range(0, len(ids), 1200):
        cid = ids[c0:c0 + 1200]; T = _streams(index, cid, L)
        inv = lambda F, K: torch.fft.irfft(F, n=L)[:, :K]
        for start, yc, w in kernels:
            m = len(yc); K = L - m + 1
            if K <= 0: continue
            g = lambda a: torch.conj(torch.fft.rfft(torch.tensor(a.astype(np.float32), device="mps"), n=L))
            uniform = bool(w.all()); scale = math.sqrt(float(yc @ yc)); nw = float(w.sum())
            dots = inv(T["FZ"] * g(yc / scale), K)
            if uniform:
                if m not in T["var"]:
                    if len(T["var"]) > 6: T["var"].clear()
                    s1 = T["c1"][:, m:] - T["c1"][:, :K]; s2 = T["c2"][:, m:] - T["c2"][:, :K]
                    T["var"][m] = torch.tensor((s2 - s1 * s1 / nw).astype(np.float32), device="mps")
                vx = T["var"][m]
            else:
                Fw = g(w); s1 = inv(T["FZ"] * Fw, K); vx = inv(T["FZ2"] * Fw, K) - s1 * s1 / nw
            hit = (vx > 0) & (dots * dots >= r2 * vx)
            if T["Fn"] is not None: hit &= ~(inv(T["Fn"] * g(w), K) > 0.5)
            pos = torch.nonzero(hit)
            if len(pos):
                r = (dots[pos[:, 0], pos[:, 1]].abs() / vx[pos[:, 0], pos[:, 1]].sqrt()).cpu().numpy()
                p = pos.cpu().numpy(); out += [(min(1.0, float(q)), int(cid[a]), int(b) - start) for q, (a, b) in zip(r, p)]
    return out


if os.environ.get("RNG_MPS", "1") == "1":
    O._correlation_candidates = _candidates
if __name__ == "__main__":
    from rngdetect.cli import main
    sys.exit(main())
