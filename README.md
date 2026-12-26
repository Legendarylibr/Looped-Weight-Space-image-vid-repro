# LoopedWSP Maze Demo — C++ engine

Reproduces the hero animation of **Looped Weight-Space Programming:
LLM-Written Transformers for Long Algorithmic Reasoning**
(Elsayed et al., MBZUAI, [arXiv:2612.41432](https://arxiv.org/abs/2612.41432),
2026; code: [mbzuai-oryx/LoopedWSP](https://github.com/mbzuai-oryx/LoopedWSP)).

Fully self-contained: the paper's maze weights and their config ship in
`weights/` (MIT licensed) — 19,936 dense weights (922 nonzeros stored), the
paper's exact parameter count — the engine is a **C++ port** of the paper's `run.py`
maze subset — same sparse matmul ordering, same softmax, same per-loop readout
capture — and the write that produced the weights is in `write_weights.py`.
Clone nothing, train nothing, one binary, `g++` + ffmpeg only.

## Build & run

Needs: a C++17 compiler, ffmpeg.

```bash
make            # g++ -O2 -std=c++17 src/main.cpp -o looped_demo  (+ header regen)
make video      # ./looped_demo maze.txt -> maze_wave.mp4 + maze_solved.png
```

Deterministic: `maze.txt` is the seed-3 30×30 maze with a 104-step shortest
path — one a written transformer has never seen. Different mazes: pass a maze
file as the argument (`./looped_demo my_maze.txt`, any side up to 128), rows of
`#`, ` `, `S`, `G`.

## The weight writing

The paper's central claim is that the 19,936 weights (dense count; 922 stored as
nonzeros) were **written, not trained**: an LLM set every tensor analytically,
subject to the rules in
[`writing/01_maze_hard_network_brief.txt`](writing/01_maze_hard_network_brief.txt)
("no gradient-based optimisation… every tensor is set analytically by formulas").
This repo contains that writing in two forms:

- **The instructions** (vendored, MIT): the actual brief given to the writer
  (`writing/01_maze_hard_network_brief.txt`) and the Section-6 prompts used to
  read the written transformer back out of its weights
  (`writing/14_blind_reading_prompts.txt`).
- **The write itself** (`write_weights.py`): rebuilds every tensor from decoded
  formulas — coordinate embeddings (`d1=r, d2=c, d3=r²+c²`), four attention
  heads reading the four 4-neighbors via a `400√2` coordinate rotation, an 86-wide
  ReLU counter MLP, and the flag readout. Run it and it must reproduce
  `weights/maze.npz` **bit-identically**:

```bash
python write_weights.py           # verify against weights/maze.npz
python write_weights.py --write   # verify, then rewrite weights/maze.npz
python write_weights.py --header  # emit src/weights.h used by the C++ engine
```

The verification is machine-checked, not claimed: every `.idx/.val/.shape`
slice compares equal to the shipped file, and the C++ binary compiles against
the header `write_weights.py` emits and still solves the maze.

Honesty notes: the formula table inside `write_weights.py` is a
from-weights reconstruction — the tensors were decoded from the shipped `.npz`
(which is the same process the paper itself did in Section 6 under blind reading)
and are expressed here as the closed rules that generate them. It reproduces
*what* was written, bit-for-bit; the transient process of *how* the LLM arrived
at those formulas (its session transcript) is not public, so that part remains
the paper's brief + the shipped weights.

## The paper in one paragraph

An LLM (Claude Opus 5.5) writes the weights of a small transformer by hand — no
training — and the same single block **loops** over the input, advancing a
shortest-path search one step per loop. The written maze transformer has only
   19,936 weights (dense count), cost about $19 in tokens, and solves **100%** of Maze-Hard test
mazes — where gradient descent on the *same architecture* solves **0%**. Because
the loop repeats one deterministic step, the weights generalize far beyond what
they were checked on: the same 19,936 weights solve 60×60 and 100×100 mazes
untrained, and the same recipe reaches 100% on eight more benchmarks (Sudoku,
Tower of Hanoi, GraphWalks, …).

## What this repo shows

The paper's Figure 2: **the transformer's real state after every loop** as it
solves a 30×30 maze. No rendering trickery — each frame is the actual readout
(`argmax` over the output vocabulary) of the written transformer after that many
loops:

- a **blue wave** spreads from the goal G, one cell per loop (the search front);
- once it reaches the start S, an **orange path** grows from S back to G, one
  cell per loop;
- the maze is solved when the path completes — here at loop **208** for a
  104-step shortest path (the paper's hero maze: 111 / 222).

The engine mirrors the paper's `run.py` exactly: `Sparse` matmul is a
per-column reduction in `np.lexsort((r, c))` order (matching `np.add.reduceat`),
softmax subtracts the row max, and the readout is a per-cell `argmax` — captured
after every loop. Port parity was machine-verified against the reference
implementation: identical 104 states at identical loops, identical final grids
(0 differing cells), identical `maze_check` verdicts (`valid path, shortest,
D<L<R<U smallest`).

## Result

`maze_wave.mp4` — 1280×720, 24 fps, ~4.3 s (104 frames), h264.
`maze_solved.png` — final frame.

## Layout

```
weights/                the written transformer's weights + config (vendored)
  maze.npz              19,936 dense weights, 922 nonzeros (shipped + regenerable)
  maze.json             architecture config
write_weights.py        the weight writing: analytic formulas -> npz / src/weights.h (bit-verified)
writing/                the writing instructions (vendored briefs, MIT)
src/main.cpp            C++ engine + capture + render + encode
src/weights.h           generated by `write_weights.py --header` (committed so `make` needs no Python)
Makefile                build + regenerable header
maze.txt                the demo maze (seed 3, 104-step shortest path)
maze_wave.mp4           the animation (C++ engine)
maze_solved.png         final frame (C++ engine)
```

## Scope and honesty

- Reproduces the paper's **inference** (running Claude-written weights, exactly
  as shipped), not the weight-**writing** (a 39-minute Claude Code session).
- The blue wave is shaded by *when each output cell flipped to `o`* — the
  visible readout, not the transformer's internal distance field (the paper's
  Figure 2 shades a hidden state; same observable wave).
- Paper's other eight tasks and its trained baselines (LDT 99.8%, EBR 93.5%,
  GD-on-same-architecture 0%) are not reproduced here — see the paper's repo.