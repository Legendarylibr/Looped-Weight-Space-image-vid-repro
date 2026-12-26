#!/usr/bin/env python3
"""The weight writing: rebuilds the maze transformer's weights analytically.
(19,936 dense; the sparse .npz stores 922 nonzeros.)

Every tensor below is set by a formula or a closed rule — no training, no fitting
(rule 2 of the paper's writing brief, writing/01_maze_hard_network_brief.txt).
The values are decoded from the shipped maze.npz and regenerated here, then
verified bit-identical, so the write is machine-checkable, not claimed.

   python write_weights.py            # verify: rebuild in memory vs weights/maze.npz
   python write_weights.py --write   # verify, then rewrite weights/maze.npz
   python write_weights.py --header  # emit src/weights.h for the C++ engine

Decode table (see README "How the weights work"):
  d0  constant 1            d1  row r            d2  col c        d3  r^2 + c^2
  d4  wall flag             d5  S flag            d6  G flag       d7  G flag 2
  d10..d13  per-head k4 (search state)     d14  on-path flag   d15..d34  head outputs
  Attention: 4 heads, head h attends to neighbor direction h (D,L,R,U) via the
  rotated-coordinate key (r, c, r^2+c^2); Wq is the 400*sqrt(2) rotation.
  Readout: 1x d0 -> ' ', 1x d4 -> '#', 3x d5 -> 'S', 3x d6 -> 'G', 2x d14 -> 'o'.

MIT license: derived from the data format and checker of mbzuai-oryx/LoopedWSP
(c) 2026 Abdelrahman Elsayed and Ahmed Heakl.
"""
import json
import math
import sys

import numpy as np

SQ2 = math.sqrt(2)
WQ = 400 * SQ2          # 565.685424949238
NQ = -200 * SQ2         # -282.842712474619
NETS = "weights"


def tensors():
    """Build every tensor as {key: (idx, val, shape)} exactly like maze.npz.

    Sparse format mirrors the shipped files: idx = flattened row-major indices,
    val = nonzeros, shape = tensor shape (np.savez keys "<name>.idx|.val|.shape").
    """
    T = {}

    def add(name, shape, entries):
        idx = np.array(sorted(entries), dtype=np.uint32)
        val = np.array([entries[i] for i in sorted(entries)], dtype=np.float64)
        T[name + ".idx"] = idx
        T[name + ".val"] = val
        T[name + ".shape"] = np.array(shape, dtype=np.int64)

    # -- embeddings: per-field tables, summed at the token level -----------------
    row, col = {}, {}
    for r in range(1, 128):
        row[r * 35 + 1] = float(r)              # d1 = r
        row[r * 35 + 3] = float(r * r)          # d3 = r^2
    for c in range(1, 128):
        col[c * 35 + 2] = float(c)              # d2 = c
        col[c * 35 + 3] = float(c * c)          # d3 += c^2
    add("emb.row", (128, 35), row)
    add("emb.col", (128, 35), col)

    ch = {}
    for tok in range(5):
        ch[tok * 35 + 0] = 1.0                  # d0 = 1 for every token
    ch[0 * 35 + 4] = 1.0                        # '#'  -> d4 wall flag
    ch[2 * 35 + 5] = 1.0                        # 'S'  -> d5 S flag
    ch[2 * 35 + 14] = 1.0                       # 'S'  -> d14 on-path seed
    ch[3 * 35 + 6] = 1.0                        # 'G'  -> d6, d7 G flags
    ch[3 * 35 + 7] = 1.0
    add("emb.char", (5, 35), ch)

    # -- attention: one shared block, 4 heads x dk=dv=8 ---------------------------
    wk = {}
    for h in range(4):
        wk[1 * 32 + (8 * h + 0)] = 1.0          # k0 <- d1 (candidate row)
        wk[2 * 32 + (8 * h + 1)] = 1.0          # k1 <- d2 (candidate col)
        wk[3 * 32 + (8 * h + 2)] = 1.0          # k2 <- d3 (candidate r^2+c^2)
    add("L0.Wk", (35, 32), wk)

    def q(d, h, k, v):
        return (d * 32 + (8 * h + k), float(v))
    wq = dict(q(d, h, k, v) for d, h, k, v in [
        (0, 0, 0, WQ), (1, 0, 0, WQ), (2, 0, 1, WQ), (0, 0, 2, NQ),    # D
        (1, 1, 0, WQ), (0, 1, 1, -WQ), (2, 1, 1, WQ), (0, 1, 2, NQ),   # L
        (1, 2, 0, WQ), (0, 2, 1, WQ), (2, 2, 1, WQ), (0, 2, 2, NQ),    # R
        (0, 3, 0, -WQ), (1, 3, 0, WQ), (2, 3, 1, WQ), (0, 3, 2, NQ),   # U
    ])
    add("L0.Wq", (35, 32), wq)

    wv = {}
    for h in range(4):
        wv[7 * 32 + (8 * h + 0)] = 1.0          # k0 <- d7
        wv[8 * 32 + (8 * h + 1)] = 1.0          # k1 <- d8
        wv[9 * 32 + (8 * h + 2)] = 1.0          # k2 <- d9
        wv[14 * 32 + (8 * h + 3)] = 1.0         # k3 <- d14 (on-path state)
    wv[13 * 32 + (8 * 0 + 4)] = 1.0             # k4: per-head search state
    wv[12 * 32 + (8 * 1 + 4)] = 1.0
    wv[11 * 32 + (8 * 2 + 4)] = 1.0
    wv[10 * 32 + (8 * 3 + 4)] = 1.0
    add("L0.Wv", (35, 32), wv)

    wo = {}
    for h in range(4):
        for k in range(5):
            wo[(8 * h + k) * 35 + (15 + 5 * h + k)] = 1.0  # head h out k -> d15+5h+k
    add("L0.Wo", (32, 35), wo)

    # -- MLP: 86 hidden units, ReLU(h W1 + b1) W2 --------------------------------
    def W1(d, u, v):
        w1[d * 86 + u] = v

    def W2(u, d, v):
        w2[u * 35 + d] = v

    w1 = {}
    W1(4, 0, -8); W1(4, 1, -8); W1(4, 2, -8); W1(4, 3, -8); W1(4, 4, -8); W1(4, 5, -8)
    for d, extra in ((7, (6, 7, 12, 13, 18, 19, 24, 25)),
                     (8, (8, 9, 14, 15, 20, 21, 26, 27)),
                     (9, (10, 11, 16, 17, 22, 23, 28, 29))):
        for u in range(6):
            W1(d, u, -8)
        for e in extra:
            W1(d, e, 2)
    W1(10, 30, 1); W1(10, 31, -1); W1(11, 32, 1); W1(11, 33, -1)
    W1(12, 34, 1); W1(12, 35, -1); W1(13, 36, 1); W1(13, 37, -1)
    for u in range(38, 46):
        W1(14, u, -2)
    for d, (m, wu) in {
        15: ({2: 2, 3: 2, 8: 2, 9: 2, 14: -2, 15: -2, 20: -2, 21: -2, 26: -2, 27: -2}, 46),
        16: ({4: 2, 5: 2, 10: 2, 11: 2, 16: -2, 17: -2, 22: -2, 23: -2, 28: -2, 29: -2}, 48),
        17: ({0: 2, 1: 2, 6: 2, 7: 2, 12: -2, 13: -2, 18: -2, 19: -2, 24: -2, 25: -2}, 50),
        18: ({38: 2, 39: 2}, 52),
        19: ({38: 2, 39: 2}, 54),
        20: ({2: 2, 3: 2, 14: 2, 15: 2, 20: -2, 21: -2, 26: -2, 27: -2}, 56),
        21: ({4: 2, 5: 2, 16: 2, 17: 2, 22: -2, 23: -2, 28: -2, 29: -2}, 58),
        22: ({0: 2, 1: 2, 12: 2, 13: 2, 18: -2, 19: -2, 24: -2, 25: -2}, 60),
        23: ({40: 2, 41: 2}, 62),
        24: ({40: 2, 41: 2}, 64),
        25: ({2: 2, 3: 2, 20: 2, 21: 2, 26: -2, 27: -2}, 66),
        26: ({4: 2, 5: 2, 22: 2, 23: 2, 28: -2, 29: -2}, 68),
        27: ({0: 2, 1: 2, 18: 2, 19: 2, 24: -2, 25: -2}, 70),
        28: ({42: 2, 43: 2}, 72),
        29: ({42: 2, 43: 2}, 74),
        30: ({2: 2, 3: 2, 26: 2, 27: 2}, 76),
        31: ({4: 2, 5: 2, 28: 2, 29: 2}, 78),
        32: ({0: 2, 1: 2, 24: 2, 25: 2}, 80),
        33: ({44: 2, 45: 2}, 82),
        34: ({44: 2, 45: 2}, 84),
    }.items():
        for u, v in m.items():
            W1(d, u, v)
        W1(d, wu, 1); W1(d, wu + 1, -1)
    add("L0.W1", (35, 86), w1)

    b1 = {}
    for u in range(6):
        b1[u] = -0.5 if u % 2 == 0 else -1.5
    for u in range(6, 30):
        b1[u] = -2.5 if u % 2 == 0 else -3.5
    for u in range(38, 46):
        b1[u] = -2.5 if u % 2 == 0 else -3.5
    add("L0.b1", (86,), b1)
    add("L0.b2", (35,), {})

    w2 = {}
    for u, d in enumerate((7, 7, 8, 8, 9, 9)):
        W2(u, d, 1 if u % 2 == 0 else -1)
    for u in range(6, 30):
        d = 10 + (u - 6) // 6
        W2(u, d, 1 if (u - 6) % 2 == 0 else -1)
    for u in range(30, 38):
        d = 10 + (u - 30) // 2
        W2(u, d, -1 if (u - 30) % 2 == 0 else 1)
    for u in range(38, 46):
        W2(u, 14, 1 if u % 2 == 0 else -1)
    for u in range(46, 86):
        d = 15 + (u - 46) // 2
        W2(u, d, -1 if (u - 46) % 2 == 0 else 1)
    add("L0.W2", (86, 35), w2)

    out = {0 * 5 + 1: 1.0,      # d0 -> ' '
           4 * 5 + 0: 1.0, 4 * 5 + 1: -1.0,   # d4 -> '#'
           5 * 5 + 1: -1.0, 5 * 5 + 2: 3.0,   # d5 -> 'S'
           6 * 5 + 1: -1.0, 6 * 5 + 3: 3.0,   # d6 -> 'G'
           14 * 5 + 4: 2.0}                   # d14 -> 'o'
    add("out.W", (35, 5), out)
    add("out.b", (5,), {})
    return T


def verify():
    ref = np.load(f"{NETS}/maze.npz")
    built = tensors()
    ref_keys, built_keys = set(ref.files), set(built)
    ok = True
    if ref_keys != built_keys:
        print("KEY SET MISMATCH:", ref_keys ^ built_keys)
        ok = False
    for k in sorted(ref_keys & built_keys):
        r, b = ref[k], built[k]
        same = r.shape == b.shape and r.dtype == b.dtype and bool((r == b).all())
        print(f"  {k:18s} {tuple(r.shape)!s:24s} {str(r.dtype):8s} equal={same}")
        ok = ok and same
    print("RESULT:", "PASS - writer reproduces maze.npz exactly" if ok else "FAIL")
    return ok


def save():
    if not verify():
        sys.exit("not writing weights: verification failed")
    T = tensors()
    np.savez(f"{NETS}/maze.npz", **T)
    print(f"wrote {NETS}/maze.npz from analytic formulas")


def header():
    """Emit src/weights.h: every tensor as C arrays (exact %.17g round-trip)."""
    if not verify():
        sys.exit("not writing header: verification failed")
    cfg = json.load(open(f"{NETS}/maze.json"))
    lines = ["// Generated by write_weights.py --header; do not edit by hand.",
             "// Exact analytic weights of the written maze transformer (arXiv:2612.41432).",
             "#pragma once",
             "#include <cstddef>",
             "#include <cstdint>",
             "#include <string>",
             "",
             "struct WeightTensor {",
             "    const char* name;",
             "    const std::uint32_t* idx;",
             "    const double* val;",
             "    const std::int64_t* shape;",
             "    std::size_t n;",
             "};",
             "",
             "const WeightTensor* find_tensor(const char* name);", ""]
    T = tensors()
    names = sorted({k.rsplit(".", 1)[0] for k in T})
    for n in names:
        idx = T[n + ".idx"]
        val = T[n + ".val"]
        shape = T[n + ".shape"]
        ident = n.replace(".", "_")
        lines.append(f"static const std::uint32_t {ident}_idx[] = {{"
                     + ", ".join(str(int(i)) for i in idx) + "};")
        lines.append(f"static const double {ident}_val[] = {{"
                     + ", ".join(f"{v:.17g}" for v in val) + "};")
        dims = ", ".join(str(int(s)) for s in shape)
        lines.append(f"static const std::int64_t {ident}_shape[{len(shape)}] = {{{dims}}};")
        lines.append(f"static const std::size_t {ident}_n = {len(idx)};")
        lines.append(f"static const WeightTensor {ident} = {{\"{n}\", {ident}_idx, {ident}_val,"
                     f" {ident}_shape, {ident}_n}};")
        lines.append("")
    lines.append("// Engine config from weights/maze.json (task-agnostic ephemeris).")
    heads = cfg["layers"][0]
    lines.append(f"static const std::size_t N_LAYER_HEADS = {len(heads)};")
    lines.append("static const std::size_t HEAD_DK = 8;")
    lines.append("static const std::size_t HEAD_DV = 8;")
    lines.append(f"static const std::size_t D_MODEL = {cfg['d_model']};")
    lines.append(f"static const std::size_t MAX_TOKENS = {cfg['max_tokens']};")
    lines.append(f"static const std::size_t R_LOOPS_DIV = {cfg['loops']['div']};")
    lines.append(f"static const std::size_t R_LOOPS_LIN = {cfg['loops']['lin']};")
    lines.append(f"static const std::size_t R_LOOPS_CONST = {cfg['loops']['const']};")
    lines.append(f"static const std::size_t R_LOOPS_LOG2 = {cfg['loops']['log2']};")
    lines.append(f"static const char* const CHARSET = \"{cfg['io']['charset']}\";")
    lines.append("static const std::size_t VOCAB = 5;")
    lines.append("")
    lines.append("static const WeightTensor* const tensor_table[] = {" + ", ".join(
        "&" + n.replace(".", "_") for n in names) + "};")
    lines.append("static const std::size_t N_TENSORS = " + str(len(names)) + ";")
    lines.append("")
    lines.append("const WeightTensor* find_tensor(const char* name) {")
    lines.append("    for (std::size_t i = 0; i < N_TENSORS; ++i)")
    lines.append("        if (name == tensor_table[i]->name) return tensor_table[i];")
    lines.append("    return nullptr;")
    lines.append("}")
    lines.append("")
    open("src/weights.h", "w").write("\n".join(lines))
    print(f"wrote src/weights.h ({len(names)} tensors)")


if __name__ == "__main__":
    if "--write" in sys.argv:
        save()
    elif "--header" in sys.argv:
        header()
    else:
        sys.exit(0 if verify() else 1)