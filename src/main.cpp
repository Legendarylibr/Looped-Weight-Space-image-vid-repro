// Looped Weight-Space Programming (arXiv:2612.41432) — maze demo, C++ port.
//
// Runs the written 19,936-weight maze transformer one loop at a time, records
// the real per-loop readout grids, renders the wave + S->G path animation
// (1280x720) and encodes it with ffmpeg. No training, no external deps beyond
// g++ and ffmpeg; weights come from src/weights.h (write_weights.py --header).
//
// The engine mirrors the paper's run.py exactly: sparse matmul is a
// per-column reduction over entries in np.lexsort((r, c)) order (c primary,
// r secondary — the same group ordering np.add.reduceat sums) and softmax
// subtracts the row max.
// MIT license: derived from mbzuai-oryx/LoopedWSP (c) 2026 Elsayed & Heakl.

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "weights.h"

// ---------------------------------------------------------------- sparse
struct Sparse {
    Sparse() = default;
    explicit Sparse(const WeightTensor& t) { init(t); }
    size_t rows = 0, cols = 0;
    std::vector<size_t> col_of;    // per entry, lexsort (r,c) order
    std::vector<size_t> row_of;
    std::vector<double> val;
    std::vector<size_t> col_start; // start index in col_of for each unique col
    std::vector<size_t> col_idx;   // unique columns, sorted

    void init(const WeightTensor& t) {
        rows = (size_t)t.shape[0];
        cols = (size_t)t.shape[1];
        size_t n = t.n;
        std::vector<std::array<size_t, 3>> e(n);  // r, c, k
        for (size_t k = 0; k < n; ++k) {
            size_t r = t.idx[k] / cols;
            size_t c = t.idx[k] % cols;
            e[k] = {r, c, k};
        }
        // np.lexsort((r, c)): the LAST key is primary → sort by c, then r
        std::sort(e.begin(), e.end(), [](auto& a, auto& b) {
            return a[1] != b[1] ? a[1] < b[1] : a[0] < b[0];
        });
        col_of.resize(n); row_of.resize(n); val.resize(n);
        for (size_t k = 0; k < n; ++k) {
            row_of[k] = e[k][0];
            col_of[k] = e[k][1];
            val[k] = t.val[e[k][2]];
        }
        // unique columns in first-seen order + start indices (np.unique return_index)
        for (size_t k = 0; k < n; ++k) {
            if (col_idx.empty() || col_of[k] != col_of[k - 1]) {
                col_idx.push_back(col_of[k]);
                col_start.push_back(k);
            }
        }
    }

    // out = x @ W, float64, same summation order as numpy reduceat
    std::vector<double> matmul(const std::vector<double>& x, size_t xrows) const {
        std::vector<double> out(xrows * cols, 0.0);
        for (size_t c = 0; c < col_idx.size(); ++c) {
            size_t begin = col_start[c], end;
            end = (c + 1 < col_idx.size()) ? col_start[c + 1] : col_of.size();
            size_t col = col_idx[c];
            for (size_t r = 0; r < xrows; ++r) {
                double s = 0.0;
                for (size_t k = begin; k < end; ++k)
                    s += x[r * this->rows + row_of[k]] * val[k];
                out[r * cols + col] = s;
            }
        }
        return out;
    }
};

struct Net {
    Sparse emb_row, emb_col, emb_char;
    Sparse Wq, Wk, Wv, Wo, W1, W2, outW;
    std::vector<double> b1, b2, b_out;
    size_t d_model, max_tokens, n_heads, dk, dv;
};

static Net net;  // Sparse now default-constructible; members assigned in load_net()

void load_net() {
    auto get = [](const char* n) { return find_tensor(n); };
    net.emb_row = Sparse(*get("emb.row"));
    net.emb_col = Sparse(*get("emb.col"));
    net.emb_char = Sparse(*get("emb.char"));
    net.Wq   = Sparse(*get("L0.Wq"));
    net.Wk   = Sparse(*get("L0.Wk"));
    net.Wv   = Sparse(*get("L0.Wv"));
    net.Wo   = Sparse(*get("L0.Wo"));
    net.W1   = Sparse(*get("L0.W1"));
    net.W2   = Sparse(*get("L0.W2"));
    net.outW = Sparse(*get("out.W"));
    auto b = get("L0.b1");
    net.b1.assign((size_t)b->shape[0], 0.0);
    for (size_t k = 0; k < b->n; ++k) net.b1[b->idx[k]] = b->val[k];
    b = get("L0.b2");
    net.b2.assign((size_t)b->shape[0], 0.0);
    for (size_t k = 0; k < b->n; ++k) net.b2[b->idx[k]] = b->val[k];
    b = get("out.b");
    net.b_out.assign((size_t)b->shape[0], 0.0);
    for (size_t k = 0; k < b->n; ++k) net.b_out[b->idx[k]] = b->val[k];
    net.d_model = D_MODEL;
    net.max_tokens = MAX_TOKENS;
    net.n_heads = N_LAYER_HEADS;
    net.dk = HEAD_DK;
    net.dv = HEAD_DV;
}

// ---------------------------------------------------------------- engine
static std::vector<double> softmax_rows(std::vector<double> s, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        double m = -1e300;
        for (size_t c = 0; c < cols; ++c) m = std::max(m, s[r * cols + c]);
        for (size_t c = 0; c < cols; ++c) s[r * cols + c] = std::exp(s[r * cols + c] - m);
        double sum = 0;
        for (size_t c = 0; c < cols; ++c) sum += s[r * cols + c];
        for (size_t c = 0; c < cols; ++c) s[r * cols + c] /= sum;
    }
    return s;
}

// one pass of the shared block (mask "none": no KV cache)
static void layer(std::vector<double>& h, size_t n) {
    auto Q = net.Wq.matmul(h, n);
    auto K = net.Wk.matmul(h, n);
    auto V = net.Wv.matmul(h, n);
    const size_t dkk = net.n_heads * net.dk;   // 32
    const size_t dvv = net.n_heads * net.dv;   // 32
    std::vector<double> outs(n * dvv, 0.0);
    double scale = std::sqrt((double)net.dk);
    for (size_t hd = 0; hd < net.n_heads; ++hd) {
        size_t q0 = hd * net.dk;
        std::vector<double> scores(n * n, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) {
                double s = 0;
                for (size_t d = 0; d < net.dk; ++d)
                    s += Q[i * dkk + q0 + d] * K[j * dkk + q0 + d];
                scores[i * n + j] = s / scale;
            }
        auto sm = softmax_rows(std::move(scores), n, n);
        for (size_t i = 0; i < n; ++i)
            for (size_t d = 0; d < net.dv; ++d) {
                double s = 0;
                for (size_t j = 0; j < n; ++j)
                    s += sm[i * n + j] * V[j * dvv + q0 + d];
                outs[i * dvv + q0 + d] = s;
            }
    }
    auto wo = net.Wo.matmul(outs, n);
    for (size_t i = 0; i < n * net.d_model; ++i) h[i] += wo[i];
    size_t nh = net.W1.cols;
    auto w1 = net.W1.matmul(h, n);
    std::vector<double> act(n * nh);
    for (size_t i = 0; i < n * nh; ++i) {
        double v = w1[i] + net.b1[i % nh];
        act[i] = v > 0 ? v : 0.0;
    }
    auto w2 = net.W2.matmul(act, n);
    for (size_t i = 0; i < n * net.d_model; ++i) h[i] += w2[i] + net.b2[i % net.d_model];
}

static size_t r_loops(size_t n_input) {
    return R_LOOPS_CONST + R_LOOPS_LIN * ((n_input + R_LOOPS_DIV - 1) / R_LOOPS_DIV)
         + R_LOOPS_LOG2 * (size_t)std::ceil(std::log2((double)std::max<size_t>(n_input, 2)));
}

// sparse table lookup: row vid -> its dense row of the embedding (small, dense-ish)
static std::vector<double> emb_row_of(const Sparse& emb, size_t vid, size_t d_model) {
    std::vector<double> v(d_model, 0.0);
    for (size_t k = 0; k < emb.val.size(); ++k)
        if (emb.row_of[k] == vid) v[emb.col_of[k]] = emb.val[k];
    return v;
}

static std::vector<double> embed(const std::vector<std::array<size_t, 3>>& toks) {
    size_t n = toks.size();
    std::vector<double> h(n * net.d_model, 0.0);
    for (size_t i = 0; i < n; ++i) {
        auto a = emb_row_of(net.emb_row, toks[i][0], net.d_model);
        auto b = emb_row_of(net.emb_col, toks[i][1], net.d_model);
        auto c = emb_row_of(net.emb_char, toks[i][2], net.d_model);
        for (size_t d = 0; d < net.d_model; ++d)
            h[i * net.d_model + d] = a[d] + b[d] + c[d];
    }
    return h;
}

static std::string readout(const std::vector<double>& h, const std::string& charset, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        size_t best = 0; double bv = -1e300;
        for (size_t v = 0; v < VOCAB; ++v) {
            double logit = net.b_out[v];
            for (size_t k = 0; k < net.outW.val.size(); ++k)
                if (net.outW.col_of[k] == v)
                    logit += h[i * net.d_model + net.outW.row_of[k]] * net.outW.val[k];
            if (logit > bv) { bv = logit; best = v; }
        }
        s += charset[best];
    }
    return s;
}

// ---------------------------------------------------------------- render
// tiny 5x7 bitmap font for the captions (space is row 0)
static const unsigned char FONT_5X7[][7] = {
    {0,0,0,0,0,0,0},                // ' '
    {4,4,4,0,4,0,0},                // '!'
    {10,10,0,0,0,0,0},              // '"'
    {10,10,31,10,31,10,10},         // '#'
    {4,15,20,14,5,30,4},            // '$'
    {24,25,2,4,8,19,3},             // '%'
    {12,18,20,8,21,18,13},          // '&'
    {4,4,0,0,0,0,0},                // '\''
    {2,4,8,8,8,4,2},                // '('
    {8,4,2,2,2,4,8},                // ')'
    {0,4,21,14,21,4,0},             // '*'
    {0,4,4,31,4,4,0},               // '+'
    {0,0,0,0,0,4,8},                // ','
    {0,0,0,31,0,0,0},               // '-'
    {0,0,0,0,0,4,0},                // '.'
    {1,2,4,8,16,0,0},               // '/'
    {14,17,19,21,25,17,14},         // '0'
    {4,12,4,4,4,4,14},              // '1'
    {14,17,1,2,4,8,31},             // '2'
    {31,2,4,2,1,17,14},             // '3'
    {2,6,10,18,31,2,2},             // '4'
    {31,16,30,1,1,17,14},           // '5'
    {6,8,16,30,17,17,14},           // '6'
    {31,1,2,4,8,8,8},               // '7'
    {14,17,17,14,17,17,14},         // '8'
    {14,17,17,15,1,2,12},           // '9'
    {0,4,0,0,4,0,0},                // ':'
    {0,4,0,0,4,8,0},                // ';'
    {2,4,8,16,8,4,2},               // '<'
    {0,0,31,0,31,0,0},              // '='
    {8,4,2,1,2,4,8},                // '>'
    {14,17,2,4,4,0,4},              // '?'
    {14,17,23,21,23,16,14},         // '@'
    {14,17,17,31,17,17,17},         // 'A'
    {30,17,17,30,17,17,30},         // 'B'
    {14,17,16,16,16,17,14},         // 'C'
    {30,17,17,17,17,17,30},         // 'D'
    {31,16,16,30,16,16,31},         // 'E'
    {31,16,16,30,16,16,16},         // 'F'
    {14,17,16,23,17,17,14},         // 'G'
    {17,17,17,31,17,17,17},         // 'H'
    {14,4,4,4,4,4,14},              // 'I'
    {1,1,1,1,1,17,14},              // 'J'
    {17,18,20,24,20,18,17},         // 'K'
    {16,16,16,16,16,16,31},         // 'L'
    {17,27,21,21,17,17,17},         // 'M'
    {17,25,21,19,17,17,17},         // 'N'
    {14,17,17,17,17,17,14},         // 'O'
    {30,17,17,30,16,16,16},         // 'P'
    {14,17,17,17,21,18,13},         // 'Q'
    {30,17,17,30,20,18,17},         // 'R'
    {15,16,16,14,1,1,30},           // 'S'
    {31,4,4,4,4,4,4},               // 'T'
    {17,17,17,17,17,17,14},         // 'U'
    {17,17,17,17,17,10,4},          // 'V'
    {17,17,17,21,21,27,17},         // 'W'
    {17,17,10,4,10,17,17},          // 'X'
    {17,17,10,4,4,4,4},             // 'Y'
    {31,1,2,4,8,16,31},             // 'Z'
    {14,8,8,8,8,8,14},              // '['
    {0,16,8,4,2,1,0},               // '\\'
    {14,2,2,2,2,2,14},              // ']'
    {4,10,0,0,0,0,0},               // '^'
    {0,0,0,0,0,0,31},               // '_'
    {8,4,0,0,0,0,0},                // '`'
    {0,0,14,1,15,17,15},            // 'a'
    {16,16,30,17,17,17,30},         // 'b'
    {0,0,14,16,16,16,14},           // 'c'
    {1,1,15,17,17,17,15},           // 'd'
    {0,0,14,17,31,16,14},           // 'e'
    {2,4,4,14,4,4,4},               // 'f'
    {0,0,15,17,17,15,1},            // 'g'
    {16,16,30,17,17,17,17},         // 'h'
    {4,0,4,4,4,4,4},                // 'i'
    {2,0,2,2,2,2,18},               // 'j'
    {16,16,18,20,24,20,18},         // 'k'
    {4,4,4,4,4,4,4},                // 'l'
    {0,0,26,21,21,21,21},           // 'm'
    {0,0,30,17,17,17,17},           // 'n'
    {0,0,14,17,17,17,14},           // 'o'
    {0,0,30,17,17,30,16},           // 'p'
    {0,0,15,17,17,15,1},            // 'q'
    {0,0,22,25,16,16,16},           // 'r'
    {0,0,15,16,14,1,30},            // 's'
    {4,4,14,4,4,4,2},               // 't'
    {0,0,17,17,17,17,14},           // 'u'
    {0,0,17,17,17,10,4},            // 'v'
    {0,0,17,17,21,21,10},           // 'w'
    {0,0,17,10,4,10,17},            // 'x'
    {0,0,17,17,17,15,1},            // 'y'
    {0,0,31,2,4,8,31},              // 'z'
    {2,4,4,8,4,4,2},                // '{'
    {4,4,4,4,4,4,4},                // '|'
    {8,4,4,2,4,4,8},                // '}'
    {0,20,10,0,0,0,0},              // '~'
    {0,8,21,2,21,8,0},              // del-ish
};

static void draw_text(std::vector<unsigned char>& frame, int x, int y, const std::string& text,
                      int W, int H, unsigned char r, unsigned char g, unsigned char b, int scale = 2) {
    int cx = x;
    for (char ch : text) {
        if (cx + 7 * scale > W) break;
        if (ch == ' ') { cx += 4 * scale; continue; }
        if (ch < 33 || ch > 126) { cx += 4 * scale; continue; }
        const unsigned char* g7 = FONT_5X7[ch - 32];
        for (int row = 0; row < 7; ++row)
            for (int col = 0; col < 5; ++col)
                if (g7[row] & (1 << (4 - col)))
                    for (int dy = 0; dy < scale; ++dy)
                        for (int dx = 0; dx < scale; ++dx) {
                            int px = cx + col * scale + dx, py = y + row * scale + dy;
                            if (px >= 0 && py >= 0 && px < W && py < H) {
                                size_t o = ((size_t)py * W + px) * 3;
                                frame[o] = r; frame[o + 1] = g; frame[o + 2] = b;
                            }
                        }
        cx += 6 * scale;
    }
}

static void render_frame(size_t t, const std::string& s, size_t n, const std::vector<long>& flip,
                         const std::vector<size_t>& path, long start_path_t,
                         std::vector<unsigned char>& frame, int W, int H, int CELL) {
    (void)flip; (void)path; (void)start_path_t; (void)t;
    int ox = (W - (int)n * CELL) / 2, oy = (H - (int)n * CELL) / 2;
    auto fill = [&](int x0, int y0, int x1, int y1, unsigned char r, unsigned char g, unsigned char b) {
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                if (x < 0 || y < 0 || x >= W || y >= H) continue;
                size_t o = ((size_t)y * W + x) * 3;
                frame[o] = r; frame[o + 1] = g; frame[o + 2] = b;
            }
    };
    auto shade = [](double k, unsigned char& r, unsigned char& g, unsigned char& b) {
        k = std::max(0.0, std::min(1.0, k));
        r = (unsigned char)(24 + 60 * k); g = (unsigned char)(90 + 120 * k); b = (unsigned char)(160 + 60 * k);
    };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            size_t o = ((size_t)y * W + x) * 3;
            frame[o] = 10; frame[o + 1] = 12; frame[o + 2] = 18;   // bg
        }
    for (size_t i = 0; i < s.size(); ++i) {
        size_t r = i / n, c = i % n;
        unsigned char cr, cg, cb;
        char ch = s[i];
        if (ch == '#')       { cr = 30;  cg = 32;  cb = 42; }
        else if (ch == 'S')  { cr = 255; cg = 150; cb = 40; }
        else if (ch == 'G')  { cr = 70;  cg = 240; cb = 120; }
        else if (ch == 'o')  { double k = (double)((long)t - (flip[i] >= 0 ? flip[i] : (long)t) + 1) / 24.0; shade(k, cr, cg, cb); }
        else                 { cr = 16;  cg = 18;  cb = 26; }
        fill((int)(ox + c * CELL), (int)(oy + r * CELL),
             (int)(ox + (c + 1) * CELL - 1), (int)(oy + (r + 1) * CELL - 1), cr, cg, cb);
    }
    if ((long)t >= start_path_t)
        for (size_t k = 0; k < path.size(); ++k)
            if (k <= (size_t)((long)t - start_path_t)) {
                size_t rr = path[k] / n, cc = path[k] % n;
                fill((int)(ox + cc * CELL + 3), (int)(oy + rr * CELL + 3),
                     (int)(ox + (cc + 1) * CELL - 4), (int)(oy + (rr + 1) * CELL - 4),
                     255, (unsigned char)(140 + 40 * (k % 2)), 30);
            }
    // captions (matches the Python demo's text)
    int ocount = 0;
    for (char ch : s) ocount += ch == 'o';
    draw_text(frame, 24, 20, "Looped Weight-Space Programming - written transformer runs once per loop",
              W, H, 220, 224, 235);
    draw_text(frame, 24, 46, "loop " + std::to_string(t) + "   |   cells on path: "
              + std::to_string(ocount) + " / " + std::to_string(path.size()), W, H, 150, 158, 175);
    draw_text(frame, 24, H - 40, "real per-loop state of the 19,936-weight transformer (C++, no training)",
              W, H, 110, 116, 132);
}

// ---------------------------------------------------------------- main
static std::string read_file(const char* path) {
    std::ifstream f(path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    const char* maze_path = argc > 1 ? argv[1] : "maze.txt";
    std::string maze = read_file(maze_path);
    if (maze.empty()) { std::cerr << "cannot read " << maze_path << "\n"; return 2; }
    std::vector<std::string> rows;
    {
        std::string cur;
        for (char ch : maze) {
            if (ch == '\n') { if (!cur.empty()) { rows.push_back(cur); cur.clear(); } }
            else cur += ch;
        }
        if (!cur.empty()) rows.push_back(cur);
    }
    size_t n = rows.size();
    for (auto& r : rows) r.resize(n, ' ');
    std::string charset = CHARSET;   // "# SGo"
    std::vector<std::array<size_t, 3>> toks;
    std::string q;
    for (size_t r = 0; r < n; ++r)
        for (size_t c = 0; c < n; ++c) {
            size_t pos = charset.find(rows[r][c]);
            size_t ch = pos == std::string::npos ? 0 : pos;
            toks.push_back({r, c, ch});
            q += charset[ch];
        }

    load_net();
    size_t R = r_loops(toks.size());
    auto h = embed(toks);

    // per-loop capture: record only when the grid flips (same logic as the Python demo)
    std::vector<std::pair<size_t, std::string>> states;
    std::string last;
    long stable = 0;
    bool wave_started = false;
    for (size_t t = 0; t < R; ++t) {
        layer(h, toks.size());
        std::string s = readout(h, charset, toks.size());
        if (s != last) {
            states.push_back({t + 1, s});
            last = s;
            wave_started = wave_started || s.find('o') != std::string::npos;
            stable = 0;
        } else if (wave_started) {
            ++stable;
            if (stable >= 200) break;
        }
    }
    std::cout << "captured " << states.size() << " loop states up to "
              << states.back().first << " of " << R << " max loops\n";

    // flip time per cell
    std::vector<long> flip(n * n, -1);
    for (auto& [t, s] : states)
        for (size_t i = 0; i < s.size(); ++i)
            if (s[i] == 'o' && flip[i] < 0) flip[i] = (long)t;

    // independent BFS from G (maze_check port from run.py)
    auto nb = [&](size_t ci) {
        std::vector<size_t> p;
        size_t r = ci / n, c = ci % n;
        if (r + 1 < n) p.push_back((r + 1) * n + c);     // D
        if (c > 0) p.push_back(r * n + (c - 1));          // L
        if (c + 1 < n) p.push_back(r * n + (c + 1));      // R
        if (r > 0) p.push_back((r - 1) * n + c);          // U
        return p;
    };
    size_t si = q.find('S'), gi = q.find('G');
    std::vector<int> dist(n * n, -1);
    std::vector<size_t> queue = {gi};
    dist[gi] = 0;
    for (size_t hd = 0; hd < queue.size(); ++hd)
        for (size_t x : nb(queue[hd]))
            if (q[x] != '#' && dist[x] < 0) { dist[x] = dist[queue[hd]] + 1; queue.push_back(x); }
    std::vector<size_t> path;
    {
        // display path: same neighbor order as the Python demo's bfs_path (L, R, U, D)
        auto nb_disp = [&](size_t ci) {
            std::vector<size_t> q2;
            size_t rr = ci / n, cc = ci % n;
            if (cc > 0) q2.push_back(ci - 1);                 // L
            if (cc + 1 < n) q2.push_back(ci + 1);             // R
            if (rr > 0) q2.push_back(ci - n);                 // U
            if (rr + 1 < n) q2.push_back(ci + n);             // D
            return q2;
        };
        size_t p = si;
        while (dist[si] >= 0 && p != gi) {
            bool moved = false;
            for (size_t x : nb_disp(p))
                if (dist[x] == dist[p] - 1) { p = x; moved = true; break; }
            if (!moved) break;
            path.push_back(p);
        }
    }
    long start_path_t = (long)R;
    if (!path.empty() && flip[path[0]] >= 0) start_path_t = flip[path[0]];
    std::cout << "maze path length " << path.size() << " wave reaches S at loop " << start_path_t << "\n";

    // independent checker: valid single S->G path, shortest, D<L<R<U-smallest
    std::string out = states.back().second;
    std::string best = q;
    if (dist[si] >= 0) {
        size_t p2 = si;
        while (p2 != gi) {
            for (size_t x : nb(p2))
                if (dist[x] == dist[p2] - 1) { p2 = x; break; }
            best[p2] = (p2 == gi) ? 'G' : 'o';
        }
    }
    std::vector<bool> marked(n * n, false);
    size_t marked_cnt = 0;
    for (size_t i = 0; i < out.size(); ++i)
        if (out[i] == 'o' || out[i] == 'S' || out[i] == 'G') { marked[i] = true; ++marked_cnt; }
    bool valid = out.size() == q.size();
    for (size_t i = 0; i < q.size() && valid; ++i)
        if (!(q[i] == out[i] || (q[i] == ' ' && out[i] == 'o'))) valid = false;
    for (size_t i = 0; i < q.size() && valid; ++i)
        if (marked[i]) {
            int cnt = 0;
            for (size_t x : nb(i)) if (marked[x]) ++cnt;
            if (cnt != ((i == si || i == gi) ? 1 : 2)) valid = false;
        }
    {
        std::vector<bool> seen(n * n, false);
        std::vector<size_t> que = {si};
        seen[si] = true;
        for (size_t hd = 0; hd < que.size(); ++hd)
            for (size_t x : nb(que[hd]))
                if (marked[x] && !seen[x]) { seen[x] = true; que.push_back(x); }
        size_t seen_cnt = 0;
        for (size_t i = 0; i < q.size(); ++i) seen_cnt += seen[i];
        valid = valid && seen_cnt == marked_cnt;
    }
    bool shortest = valid && (long)(marked_cnt - 1) == (long)dist[si];
    bool smallest = best == out;
    std::cout << "final check: valid path " << (valid ? "True" : "False")
              << " shortest " << (shortest ? "True" : "False")
              << " D<L<R<U smallest " << (smallest ? "True" : "False") << "\n";
    if (getenv("PP_DUMP")) {
        FILE* f = fopen(getenv("PP_DUMP"), "w");
        if (f) { fwrite(out.data(), 1, out.size(), f); fclose(f); }
    }

    // render + encode
    if (getenv("PP_DUMP_STATES")) {
        FILE* f = fopen(getenv("PP_DUMP_STATES"), "w");
        if (f) {
            for (auto& [t, s] : states) { fprintf(f, "%zu %s\n", t, s.c_str()); }
            fclose(f);
        }
    }
    const int W = 1280, H = 720, CELL = 18;
    std::vector<unsigned char> frame((size_t)W * H * 3);
    FILE* enc = popen("ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s 1280x720 -r 24 -i - "
                      "-c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p maze_wave.mp4", "w");
    if (!enc) { std::cerr << "ffmpeg not found\n"; return 2; }
    for (auto& [t, s] : states) {
        render_frame(t, s, n, flip, path, start_path_t, frame, W, H, CELL);
        fwrite(frame.data(), 1, frame.size(), enc);
    }
    pclose(enc);

    render_frame(0, out, n, flip, path, start_path_t, frame, W, H, CELL);
    FILE* png = popen("ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s 1280x720 -i - "
                      "-frames:v 1 maze_solved.png", "w");
    if (!png) return 2;
    fwrite(frame.data(), 1, frame.size(), png);
    pclose(png);
    return 0;
}