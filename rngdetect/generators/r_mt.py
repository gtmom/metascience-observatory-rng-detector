"""R's default RNG: set.seed(n) with Mersenne-Twister and Inversion normals.

rnorm by inversion consumes exactly two uniforms per normal, so an odd number of prior
runif draws shifts the pairing: even/odd streams again. Streams are produced by Rscript at
index-build time and cached, so screening needs no R.

Without Rscript the same streams are computed here (`native_many`): R's seed scrambling, MT19937,
fixup() and inversion with BIG = 2^27. Differences from Rscript are at rounding level (scipy's
`ndtri` against R's `qnorm`).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import numpy as np

_R_SCRIPT = r"""
args <- commandArgs(trailingOnly = TRUE)
family <- args[1]; alignment <- args[2]; length <- as.integer(args[3]); out <- args[4]
seeds <- as.integer(readLines(args[5]))
con <- file(out, "wb")
for (s in seeds) {
  set.seed(s)
  if (family == "uniform") {
    v <- runif(length)
  } else {
    if (alignment == "odd") runif(1)
    v <- rnorm(length)
  }
  writeBin(as.double(v), con, size = 8, endian = "little")
}
close(con)
"""


def rscript_available() -> bool:
    return shutil.which("Rscript") is not None


def _native_uniforms(seed: int, n: int) -> np.ndarray:
    x = seed & 0xFFFFFFFF
    for _ in range(50):                             # set.seed(): initial scrambling
        x = (69069 * x + 1) & 0xFFFFFFFF
    state = np.empty(625, dtype=np.uint64)          # state[0] is R's position word, then the 624 MT words
    for j in range(625):
        x = (69069 * x + 1) & 0xFFFFFFFF
        state[j] = x
    rs = np.random.RandomState()
    rs.set_state(("MT19937", state[1:].astype(np.uint32), 624))
    words = np.frombuffer(rs.bytes(4 * n), dtype="<u4").astype(np.float64)
    half = 0.5 * 2.328306437080797e-10              # fixup(): keep draws inside (0, 1)
    return np.clip(words * 2.3283064365386963e-10, half, 1 - half)


def native_many(family: str, alignment: str, seeds: list[int], length: int) -> np.ndarray:
    """`generate_many` without R."""
    from scipy.special import ndtri
    big = 134217728
    out = np.empty((len(seeds), length))
    for i, s in enumerate(seeds):
        if family == "uniform":
            out[i] = _native_uniforms(s, length)
        else:                                       # rnorm by inversion: two uniforms per draw
            skip = 1 if alignment == "odd" else 0
            u = _native_uniforms(s, 2 * length + 1)[skip:skip + 2 * length]
            out[i] = ndtri((np.floor(big * u[0::2]) + u[1::2]) / big)
    return out


def generate_many(family: str, alignment: str, seeds: list[int], length: int) -> np.ndarray:
    if not rscript_available():
        return native_many(family, alignment, seeds, length)
    with tempfile.TemporaryDirectory() as td:
        script = os.path.join(td, "gen.R")
        seedf = os.path.join(td, "seeds.txt")
        out = os.path.join(td, "streams.bin")
        with open(script, "w") as f:
            f.write(_R_SCRIPT)
        with open(seedf, "w") as f:
            f.write("\n".join(str(s) for s in seeds) + "\n")
        subprocess.run(["Rscript", "--vanilla", script, family, alignment, str(length), out, seedf],
                       check=True, capture_output=True)
        arr = np.fromfile(out, dtype="<f8")
    return arr.reshape(len(seeds), length)


def generate(family: str, alignment: str, seed: int, length: int) -> np.ndarray:
    return generate_many(family, alignment, [seed], length)[0]
