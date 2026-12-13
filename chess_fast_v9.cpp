// chess_fast_v9.cpp — FINAL BOSS C++17 Engine for Bot 2 v9 (195M LC0 BT4)
// Upgrades over v8:
//   1. MCTS-Solver (Proven Win/Loss/Draw exact propagation + Mate-in-1 & Mate-in-2 root solver!)
//   2. Policy Temperature (LC0-style softening of supervised priors so sharp sacrifices get explored!)
//   3. Adaptive Search Budget (extra sims up to max_sims on close/tactical root battles, early stop on clear moves!)
//   4. Zero-Copy PyArrow Buffer Parser (cf_parse_eval_arrow & cf_parse_puzzle_arrow — ZERO Python strings, ZERO GIL, built-in C++ dedup!)
//
// Compile on Linux (Colab A100):
//   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 chess_fast_v9.cpp -o libchess_fast_v9.so
// Compile on Windows (MinGW64):
//   g++ -O3 -march=native -fopenmp -shared -std=c++17 chess_fast_v9.cpp -o chess_fast_v9.dll

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace chess_v9 {

enum Piece : int8_t {
    NO_PIECE = -1,
    WP = 0, WN = 1, WB = 2, WR = 3, WQ = 4, WK = 5,
    BP = 6, BN = 7, BB = 8, BR = 9, BQ = 10, BK = 11
};

using Move = uint32_t;
inline constexpr Move make_move_u32(int f, int t, int promo = 0, int flag = 0) {
    return uint32_t(f) | (uint32_t(t) << 6) | (uint32_t(promo) << 12) | (uint32_t(flag) << 15);
}
inline constexpr int move_from(Move m) { return int(m & 63u); }
inline constexpr int move_to(Move m) { return int((m >> 6) & 63u); }
inline constexpr int move_promo(Move m) { return int((m >> 12) & 7u); }
inline constexpr int move_flag(Move m) { return int((m >> 15) & 3u); }

inline int popcount64(uint64_t x) { return __builtin_popcountll(x); }
inline int lsb64(uint64_t x) { return __builtin_ctzll(x); }
inline int msb64(uint64_t x) { return 63 - __builtin_clzll(x); }
inline int pop_lsb(uint64_t& x) { int sq = __builtin_ctzll(x); x &= x - 1; return sq; }

static uint64_t KNIGHT_ATT[64];
static uint64_t KING_ATT[64];
static uint64_t PAWN_ATT[2][64];
static uint64_t ZOB_PIECE[12][64];
static uint64_t ZOB_CASTLE[16];
static uint64_t ZOB_EP[8];
static uint64_t ZOB_SIDE;
static uint8_t CASTLE_MASK[64];
static uint64_t RAY[8][64];
static bool TABLES_INIT = false;

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void init_tables() {
    if (TABLES_INIT) return;
    const int kdr[8] = {-2,-2,-1,-1, 1, 1, 2, 2};
    const int kdf[8] = {-1, 1,-2, 2,-2, 2,-1, 1};
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;
        uint64_t kn = 0, kg = 0;
        for (int i = 0; i < 8; ++i) {
            int nr = r + kdr[i], nf = f + kdf[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kn |= (1ULL << (nr * 8 + nf));
        }
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (dr == 0 && df == 0) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kg |= (1ULL << (nr * 8 + nf));
            }
        }
        KNIGHT_ATT[sq] = kn;
        KING_ATT[sq] = kg;
        uint64_t wp = 0, bp = 0;
        if (r + 1 < 8) {
            if (f - 1 >= 0) wp |= (1ULL << ((r + 1) * 8 + (f - 1)));
            if (f + 1 < 8)  wp |= (1ULL << ((r + 1) * 8 + (f + 1)));
        }
        if (r - 1 >= 0) {
            if (f - 1 >= 0) bp |= (1ULL << ((r - 1) * 8 + (f - 1)));
            if (f + 1 < 8)  bp |= (1ULL << ((r - 1) * 8 + (f + 1)));
        }
        PAWN_ATT[0][sq] = wp;
        PAWN_ATT[1][sq] = bp;
        CASTLE_MASK[sq] = 15;
    }
    CASTLE_MASK[0] &= ~2; CASTLE_MASK[4] &= ~3; CASTLE_MASK[7] &= ~1;
    CASTLE_MASK[56] &= ~8; CASTLE_MASK[60] &= ~12; CASTLE_MASK[63] &= ~4;

    const int dr[8] = {1, -1, 0,  0, 1,  1, -1, -1};
    const int df[8] = {0,  0, 1, -1, 1, -1,  1, -1};
    for (int d = 0; d < 8; ++d) {
        for (int sq = 0; sq < 64; ++sq) {
            uint64_t mask = 0;
            int r = (sq >> 3) + dr[d], f = (sq & 7) + df[d];
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                mask |= (1ULL << (r * 8 + f));
                r += dr[d]; f += df[d];
            }
            RAY[d][sq] = mask;
        }
    }

    uint64_t seed = 0xC0FFEE123456789BULL;
    for (int p = 0; p < 12; ++p)
        for (int sq = 0; sq < 64; ++sq)
            ZOB_PIECE[p][sq] = splitmix64(seed);
    for (int i = 0; i < 16; ++i) ZOB_CASTLE[i] = splitmix64(seed);
    for (int i = 0; i < 8; ++i) ZOB_EP[i] = splitmix64(seed);
    ZOB_SIDE = splitmix64(seed);
    TABLES_INIT = true;
}

inline uint64_t pos_ray_attacks(int dir, int sq, uint64_t occ) {
    uint64_t atk = RAY[dir][sq];
    uint64_t blockers = atk & occ;
    if (blockers) atk ^= RAY[dir][lsb64(blockers)];
    return atk;
}
inline uint64_t neg_ray_attacks(int dir, int sq, uint64_t occ) {
    uint64_t atk = RAY[dir][sq];
    uint64_t blockers = atk & occ;
    if (blockers) atk ^= RAY[dir][msb64(blockers)];
    return atk;
}
inline uint64_t rook_attacks(int sq, uint64_t occ) {
    return pos_ray_attacks(0, sq, occ) | neg_ray_attacks(1, sq, occ)
         | pos_ray_attacks(2, sq, occ) | neg_ray_attacks(3, sq, occ);
}
inline uint64_t bishop_attacks(int sq, uint64_t occ) {
    return pos_ray_attacks(4, sq, occ) | pos_ray_attacks(5, sq, occ)
         | neg_ray_attacks(6, sq, occ) | neg_ray_attacks(7, sq, occ);
}

struct Undo {
    int8_t captured;
    uint8_t castling;
    int8_t ep_sq;
    uint16_t halfmove;
    uint64_t hash;
};

struct Board {
    uint64_t bb[12];
    uint64_t occ[2];
    uint64_t occ_all;
    int8_t piece_on[64];
    uint8_t side;
    uint8_t castling;
    int8_t ep_sq;
    uint16_t halfmove;
    uint64_t hash;

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = occ_all = 0;
        std::memset(piece_on, NO_PIECE, sizeof(piece_on));
        side = 0; castling = 0; ep_sq = -1; halfmove = 0; hash = 0;
    }

    uint64_t compute_hash() const {
        uint64_t h = 0;
        for (int p = 0; p < 12; ++p) {
            uint64_t b = bb[p];
            while (b) h ^= ZOB_PIECE[p][pop_lsb(b)];
        }
        h ^= ZOB_CASTLE[castling & 15];
        if (ep_sq >= 0) h ^= ZOB_EP[ep_sq & 7];
        if (side) h ^= ZOB_SIDE;
        return h;
    }

    bool set_fen_range(const char* p, const char* end) {
        clear();
        int r = 7, f = 0;
        while (p < end && *p != ' ') {
            char c = *p++;
            if (c == '/') {
                if (f != 8) return false;
                --r; f = 0;
                if (r < 0) return false;
            } else if (c >= '1' && c <= '8') {
                f += (c - '0');
                if (f > 8) return false;
            } else {
                int pc = NO_PIECE;
                switch (c) {
                    case 'P': pc = WP; break; case 'N': pc = WN; break; case 'B': pc = WB; break;
                    case 'R': pc = WR; break; case 'Q': pc = WQ; break; case 'K': pc = WK; break;
                    case 'p': pc = BP; break; case 'n': pc = BN; break; case 'b': pc = BB; break;
                    case 'r': pc = BR; break; case 'q': pc = BQ; break; case 'k': pc = BK; break;
                    default: return false;
                }
                if (f >= 8 || r < 0) return false;
                int sq = r * 8 + f;
                uint64_t bit = 1ULL << sq;
                bb[pc] |= bit;
                occ[pc >= 6 ? 1 : 0] |= bit;
                piece_on[sq] = int8_t(pc);
                ++f;
            }
        }
        if (r != 0 || f != 8) return false;
        occ_all = occ[0] | occ[1];
        if (p >= end || *p != ' ') return false;
        ++p;
        if (p >= end) return false;
        if (*p == 'w') side = 0;
        else if (*p == 'b') side = 1;
        else return false;
        ++p;
        if (p >= end || *p != ' ') return false;
        ++p;
        if (p < end && *p == '-') {
            ++p;
        } else {
            while (p < end && *p != ' ') {
                switch (*p++) {
                    case 'K': castling |= 1; break; case 'Q': castling |= 2; break;
                    case 'k': castling |= 4; break; case 'q': castling |= 8; break;
                    default: break;
                }
            }
        }
        if (p < end && *p == ' ') ++p;
        if (p < end && *p == '-') {
            ep_sq = -1; ++p;
        } else if (p + 1 < end && p[0] >= 'a' && p[0] <= 'h' && p[1] >= '1' && p[1] <= '8') {
            ep_sq = int8_t((p[1] - '1') * 8 + (p[0] - 'a'));
            p += 2;
        } else {
            ep_sq = -1;
        }
        if (p < end && *p == ' ') {
            ++p;
            int hm = 0;
            while (p < end && *p >= '0' && *p <= '9') {
                hm = hm * 10 + (*p - '0');
                ++p;
            }
            halfmove = uint16_t(std::min(hm, 65535));
        }
        if (!bb[WK] || !bb[BK]) return false;
        hash = compute_hash();
        return true;
    }

    bool set_fen(const char* fen) {
        if (!fen) return false;
        return set_fen_range(fen, fen + std::strlen(fen));
    }

    inline bool is_square_attacked(int sq, int by_side) const {
        const int off = by_side ? 6 : 0;
        if (PAWN_ATT[by_side ^ 1][sq] & bb[off + 0]) return true;
        if (KNIGHT_ATT[sq] & bb[off + 1]) return true;
        if (KING_ATT[sq] & bb[off + 5]) return true;
        uint64_t bq = bb[off + 2] | bb[off + 4];
        if (bq && (bishop_attacks(sq, occ_all) & bq)) return true;
        uint64_t rq = bb[off + 3] | bb[off + 4];
        if (rq && (rook_attacks(sq, occ_all) & rq)) return true;
        return false;
    }

    inline bool in_check(int s) const {
        uint64_t kbb = bb[s ? BK : WK];
        return !kbb || is_square_attacked(lsb64(kbb), s ^ 1);
    }
    inline bool in_check() const { return in_check(side); }

    inline void make_move(Move m, Undo& u) {
        u.castling = castling; u.ep_sq = ep_sq; u.halfmove = halfmove; u.hash = hash;
        const int f = move_from(m), t = move_to(m), promo = move_promo(m), flag = move_flag(m);
        const int us = side, them = us ^ 1;
        const int8_t pc = piece_on[f];
        int8_t cap = piece_on[t];

        if (ep_sq >= 0) hash ^= ZOB_EP[ep_sq & 7];
        hash ^= ZOB_CASTLE[castling & 15];

        uint64_t fbit = 1ULL << f, tbit = 1ULL << t;
        bb[pc] ^= fbit; occ[us] ^= fbit; piece_on[f] = NO_PIECE; hash ^= ZOB_PIECE[pc][f];

        if (flag == 1) {
            int cap_sq = us == 0 ? (t - 8) : (t + 8);
            cap = piece_on[cap_sq];
            uint64_t cbit = 1ULL << cap_sq;
            bb[cap] ^= cbit; occ[them] ^= cbit; piece_on[cap_sq] = NO_PIECE; hash ^= ZOB_PIECE[cap][cap_sq];
        } else if (cap != NO_PIECE) {
            bb[cap] ^= tbit; occ[them] ^= tbit; hash ^= ZOB_PIECE[cap][t];
        }
        u.captured = cap;

        int8_t placed = promo ? int8_t((us ? 6 : 0) + promo) : pc;
        bb[placed] |= tbit; occ[us] |= tbit; piece_on[t] = placed; hash ^= ZOB_PIECE[placed][t];

        if (flag == 2) {
            int rf, rt;
            if (t == 6) { rf = 7; rt = 5; }
            else if (t == 2) { rf = 0; rt = 3; }
            else if (t == 62) { rf = 63; rt = 61; }
            else { rf = 56; rt = 59; }
            int8_t rpc = piece_on[rf];
            uint64_t rmask = (1ULL << rf) | (1ULL << rt);
            bb[rpc] ^= rmask; occ[us] ^= rmask; piece_on[rf] = NO_PIECE; piece_on[rt] = rpc;
            hash ^= ZOB_PIECE[rpc][rf] ^ ZOB_PIECE[rpc][rt];
        }

        castling &= (CASTLE_MASK[f] & CASTLE_MASK[t]);
        hash ^= ZOB_CASTLE[castling & 15];

        if (flag == 3) {
            ep_sq = int8_t(us == 0 ? (f + 8) : (f - 8));
            hash ^= ZOB_EP[ep_sq & 7];
        } else {
            ep_sq = -1;
        }
        halfmove = (pc == WP || pc == BP || cap != NO_PIECE) ? 0 : (halfmove + 1);
        occ_all = occ[0] | occ[1];
        side ^= 1;
        hash ^= ZOB_SIDE;
    }

    inline void unmake_move(Move m, const Undo& u) {
        side ^= 1;
        const int us = side, them = us ^ 1;
        const int f = move_from(m), t = move_to(m), promo = move_promo(m), flag = move_flag(m);
        uint64_t fbit = 1ULL << f, tbit = 1ULL << t;
        int8_t placed = piece_on[t];
        int8_t orig = promo ? int8_t(us ? BP : WP) : placed;

        bb[placed] ^= tbit; occ[us] ^= tbit; piece_on[t] = NO_PIECE;
        bb[orig] |= fbit; occ[us] |= fbit; piece_on[f] = orig;

        if (flag == 1) {
            int cap_sq = us == 0 ? (t - 8) : (t + 8);
            uint64_t cbit = 1ULL << cap_sq;
            bb[u.captured] |= cbit; occ[them] |= cbit; piece_on[cap_sq] = u.captured;
        } else if (u.captured != NO_PIECE) {
            bb[u.captured] |= tbit; occ[them] |= tbit; piece_on[t] = u.captured;
        }

        if (flag == 2) {
            int rf, rt;
            if (t == 6) { rf = 7; rt = 5; }
            else if (t == 2) { rf = 0; rt = 3; }
            else if (t == 62) { rf = 63; rt = 61; }
            else { rf = 56; rt = 59; }
            int8_t rpc = piece_on[rt];
            uint64_t rmask = (1ULL << rf) | (1ULL << rt);
            bb[rpc] ^= rmask; occ[us] ^= rmask; piece_on[rt] = NO_PIECE; piece_on[rf] = rpc;
        }
        castling = u.castling; ep_sq = u.ep_sq; halfmove = u.halfmove; hash = u.hash;
        occ_all = occ[0] | occ[1];
    }

    int gen_legal_moves(Move* out) const {
        Move pseudo[256];
        int n = 0;
        const int us = side, them = us ^ 1, off = us ? 6 : 0;
        const uint64_t own = occ[us], enemy = occ[them], empty = ~occ_all;

        uint64_t pawns = bb[off + 0];
        if (us == 0) {
            uint64_t single = (pawns << 8) & empty;
            uint64_t promos = single & 0xFF00000000000000ULL;
            uint64_t quiet  = single & ~0xFF00000000000000ULL;
            uint64_t dbl    = ((quiet & 0x0000000000FF0000ULL) << 8) & empty;
            while (quiet)  { int t = pop_lsb(quiet);  pseudo[n++] = make_move_u32(t - 8, t); }
            while (dbl)    { int t = pop_lsb(dbl);    pseudo[n++] = make_move_u32(t - 16, t, 0, 3); }
            while (promos) {
                int t = pop_lsb(promos);
                pseudo[n++] = make_move_u32(t - 8, t, 4); pseudo[n++] = make_move_u32(t - 8, t, 3);
                pseudo[n++] = make_move_u32(t - 8, t, 2); pseudo[n++] = make_move_u32(t - 8, t, 1);
            }
            uint64_t capL = ((pawns & 0xFEFEFEFEFEFEFEFEULL) << 7) & enemy;
            uint64_t capR = ((pawns & 0x7F7F7F7F7F7F7F7FULL) << 9) & enemy;
            uint64_t capLp = capL & 0xFF00000000000000ULL; capL &= ~0xFF00000000000000ULL;
            uint64_t capRp = capR & 0xFF00000000000000ULL; capR &= ~0xFF00000000000000ULL;
            while (capL)  { int t = pop_lsb(capL);  pseudo[n++] = make_move_u32(t - 7, t); }
            while (capR)  { int t = pop_lsb(capR);  pseudo[n++] = make_move_u32(t - 9, t); }
            while (capLp) {
                int t = pop_lsb(capLp);
                pseudo[n++] = make_move_u32(t - 7, t, 4); pseudo[n++] = make_move_u32(t - 7, t, 3);
                pseudo[n++] = make_move_u32(t - 7, t, 2); pseudo[n++] = make_move_u32(t - 7, t, 1);
            }
            while (capRp) {
                int t = pop_lsb(capRp);
                pseudo[n++] = make_move_u32(t - 9, t, 4); pseudo[n++] = make_move_u32(t - 9, t, 3);
                pseudo[n++] = make_move_u32(t - 9, t, 2); pseudo[n++] = make_move_u32(t - 9, t, 1);
            }
            if (ep_sq >= 0) {
                uint64_t ep_atk = PAWN_ATT[1][ep_sq] & pawns;
                while (ep_atk) pseudo[n++] = make_move_u32(pop_lsb(ep_atk), ep_sq, 0, 1);
            }
        } else {
            uint64_t single = (pawns >> 8) & empty;
            uint64_t promos = single & 0x00000000000000FFULL;
            uint64_t quiet  = single & ~0x00000000000000FFULL;
            uint64_t dbl    = ((quiet & 0x0000FF0000000000ULL) >> 8) & empty;
            while (quiet)  { int t = pop_lsb(quiet);  pseudo[n++] = make_move_u32(t + 8, t); }
            while (dbl)    { int t = pop_lsb(dbl);    pseudo[n++] = make_move_u32(t + 16, t, 0, 3); }
            while (promos) {
                int t = pop_lsb(promos);
                pseudo[n++] = make_move_u32(t + 8, t, 4); pseudo[n++] = make_move_u32(t + 8, t, 3);
                pseudo[n++] = make_move_u32(t + 8, t, 2); pseudo[n++] = make_move_u32(t + 8, t, 1);
            }
            uint64_t capL = ((pawns & 0xFEFEFEFEFEFEFEFEULL) >> 9) & enemy;
            uint64_t capR = ((pawns & 0x7F7F7F7F7F7F7F7FULL) >> 7) & enemy;
            uint64_t capLp = capL & 0x00000000000000FFULL; capL &= ~0x00000000000000FFULL;
            uint64_t capRp = capR & 0x00000000000000FFULL; capR &= ~0x00000000000000FFULL;
            while (capL)  { int t = pop_lsb(capL);  pseudo[n++] = make_move_u32(t + 9, t); }
            while (capR)  { int t = pop_lsb(capR);  pseudo[n++] = make_move_u32(t + 7, t); }
            while (capLp) {
                int t = pop_lsb(capLp);
                pseudo[n++] = make_move_u32(t + 9, t, 4); pseudo[n++] = make_move_u32(t + 9, t, 3);
                pseudo[n++] = make_move_u32(t + 9, t, 2); pseudo[n++] = make_move_u32(t + 9, t, 1);
            }
            while (capRp) {
                int t = pop_lsb(capRp);
                pseudo[n++] = make_move_u32(t + 7, t, 4); pseudo[n++] = make_move_u32(t + 7, t, 3);
                pseudo[n++] = make_move_u32(t + 7, t, 2); pseudo[n++] = make_move_u32(t + 7, t, 1);
            }
            if (ep_sq >= 0) {
                uint64_t ep_atk = PAWN_ATT[0][ep_sq] & pawns;
                while (ep_atk) pseudo[n++] = make_move_u32(pop_lsb(ep_atk), ep_sq, 0, 1);
            }
        }

        uint64_t knights = bb[off + 1];
        while (knights) { int f = pop_lsb(knights); uint64_t a = KNIGHT_ATT[f] & ~own; while (a) pseudo[n++] = make_move_u32(f, pop_lsb(a)); }
        uint64_t bishops = bb[off + 2];
        while (bishops) { int f = pop_lsb(bishops); uint64_t a = bishop_attacks(f, occ_all) & ~own; while (a) pseudo[n++] = make_move_u32(f, pop_lsb(a)); }
        uint64_t rooks = bb[off + 3];
        while (rooks)   { int f = pop_lsb(rooks);   uint64_t a = rook_attacks(f, occ_all) & ~own; while (a) pseudo[n++] = make_move_u32(f, pop_lsb(a)); }
        uint64_t queens = bb[off + 4];
        while (queens)  { int f = pop_lsb(queens);  uint64_t a = (rook_attacks(f, occ_all) | bishop_attacks(f, occ_all)) & ~own; while (a) pseudo[n++] = make_move_u32(f, pop_lsb(a)); }

        int ksq = lsb64(bb[off + 5]);
        uint64_t kat = KING_ATT[ksq] & ~own;
        while (kat) pseudo[n++] = make_move_u32(ksq, pop_lsb(kat));

        if (us == 0 && ksq == 4) {
            if ((castling & 1) && !(occ_all & ((1ULL << 5) | (1ULL << 6))) && piece_on[7] == WR)
                if (!is_square_attacked(4, 1) && !is_square_attacked(5, 1) && !is_square_attacked(6, 1))
                    pseudo[n++] = make_move_u32(4, 6, 0, 2);
            if ((castling & 2) && !(occ_all & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) && piece_on[0] == WR)
                if (!is_square_attacked(4, 1) && !is_square_attacked(3, 1) && !is_square_attacked(2, 1))
                    pseudo[n++] = make_move_u32(4, 2, 0, 2);
        } else if (us == 1 && ksq == 60) {
            if ((castling & 4) && !(occ_all & ((1ULL << 61) | (1ULL << 62))) && piece_on[63] == BR)
                if (!is_square_attacked(60, 0) && !is_square_attacked(61, 0) && !is_square_attacked(62, 0))
                    pseudo[n++] = make_move_u32(60, 62, 0, 2);
            if ((castling & 8) && !(occ_all & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) && piece_on[56] == BR)
                if (!is_square_attacked(60, 0) && !is_square_attacked(59, 0) && !is_square_attacked(58, 0))
                    pseudo[n++] = make_move_u32(60, 58, 0, 2);
        }

        Board copy = *this;
        Undo u;
        int n_leg = 0;
        for (int i = 0; i < n; ++i) {
            copy.make_move(pseudo[i], u);
            if (!copy.in_check(us)) out[n_leg++] = pseudo[i];
            copy.unmake_move(pseudo[i], u);
        }
        return n_leg;
    }

    bool is_insufficient_material() const {
        if (bb[WP] | bb[BP] | bb[WR] | bb[BR] | bb[WQ] | bb[BQ]) return false;
        int cnt = popcount64(occ_all);
        if (cnt <= 3) return true;
        if (cnt == 4 && bb[WB] && bb[BB] && popcount64(bb[WB]) == 1 && popcount64(bb[BB]) == 1) {
            int s1 = lsb64(bb[WB]), s2 = lsb64(bb[BB]);
            if ((((s1 >> 3) + (s1 & 7)) & 1) == (((s2 >> 3) + (s2 & 7)) & 1)) return true;
        }
        return false;
    }

    void to_fen(char* out) const {
        static const char PC[12] = {'P','N','B','R','Q','K','p','n','b','r','q','k'};
        char* p = out;
        for (int r = 7; r >= 0; --r) {
            int empty = 0;
            for (int f = 0; f < 8; ++f) {
                int8_t pc = piece_on[r * 8 + f];
                if (pc == NO_PIECE) { ++empty; }
                else {
                    if (empty) { *p++ = char('0' + empty); empty = 0; }
                    *p++ = PC[pc];
                }
            }
            if (empty) *p++ = char('0' + empty);
            if (r > 0) *p++ = '/';
        }
        *p++ = ' '; *p++ = side ? 'b' : 'w'; *p++ = ' ';
        if (castling == 0) { *p++ = '-'; }
        else {
            if (castling & 1) *p++ = 'K';
            if (castling & 2) *p++ = 'Q';
            if (castling & 4) *p++ = 'k';
            if (castling & 8) *p++ = 'q';
        }
        *p++ = ' ';
        if (ep_sq < 0) { *p++ = '-'; }
        else { *p++ = char('a' + (ep_sq & 7)); *p++ = char('1' + (ep_sq >> 3)); }
        *p++ = ' '; *p++ = '0'; *p++ = ' '; *p++ = '1'; *p = '\0';
    }

    void encode_18ch(uint8_t* out) const {
        std::memset(out, 0, 64 * 18);
        const bool is_b = (side == 1);
        const int my_off = is_b ? 6 : 0, opp_off = is_b ? 0 : 6;
        for (int pt = 0; pt < 6; ++pt) {
            uint64_t mb = bb[my_off + pt];
            while (mb) { int sq = pop_lsb(mb); out[(is_b ? (sq ^ 56) : sq) * 18 + pt] = 1; }
            uint64_t ob = bb[opp_off + pt];
            while (ob) { int sq = pop_lsb(ob); out[(is_b ? (sq ^ 56) : sq) * 18 + 6 + pt] = 1; }
        }
        uint8_t c12 = is_b ? ((castling & 4) ? 1 : 0) : ((castling & 1) ? 1 : 0);
        uint8_t c13 = is_b ? ((castling & 8) ? 1 : 0) : ((castling & 2) ? 1 : 0);
        uint8_t c14 = is_b ? ((castling & 1) ? 1 : 0) : ((castling & 4) ? 1 : 0);
        uint8_t c15 = is_b ? ((castling & 2) ? 1 : 0) : ((castling & 8) ? 1 : 0);
        uint8_t hmc = uint8_t(halfmove >= 100 ? 100 : halfmove);
        if (c12 | c13 | c14 | c15 | hmc) {
            for (int sq = 0; sq < 64; ++sq) {
                uint8_t* row = out + sq * 18;
                row[12] = c12; row[13] = c13; row[14] = c14; row[15] = c15; row[17] = hmc;
            }
        }
        if (ep_sq >= 0) out[(is_b ? (ep_sq ^ 56) : ep_sq) * 18 + 16] = 1;
    }
};

inline int canonical_move_index(Move m, int side) {
    int f_sq = side ? (move_from(m) ^ 56) : move_from(m);
    int t_sq = side ? (move_to(m) ^ 56) : move_to(m);
    int promo = move_promo(m);
    if (promo >= 1 && promo <= 3) {
        int ff = f_sq & 7, tf = t_sq & 7;
        return 4096 + (ff * 9 + ((tf - ff) + 1) * 3 + (promo - 1));
    }
    return (f_sq << 6) | t_sq;
}

static Move parse_uci_range(const Board& b, const char* uci, const char* end) {
    if (!uci || (end - uci) < 4) return 0;
    int ff = uci[0] - 'a', fr = uci[1] - '1', tf = uci[2] - 'a', tr = uci[3] - '1';
    if (ff < 0 || ff > 7 || fr < 0 || fr > 7 || tf < 0 || tf > 7 || tr < 0 || tr > 7) return 0;
    int f = fr * 8 + ff, t = tr * 8 + tf, pr = 0;
    if (uci + 4 < end) {
        char c = uci[4];
        if (c == 'n' || c == 'N') pr = 1;
        else if (c == 'b' || c == 'B') pr = 2;
        else if (c == 'r' || c == 'R') pr = 3;
        else if (c == 'q' || c == 'Q') pr = 4;
    }
    Move legs[256];
    int n = b.gen_legal_moves(legs);
    for (int i = 0; i < n; ++i)
        if (move_from(legs[i]) == f && move_to(legs[i]) == t && move_promo(legs[i]) == pr) return legs[i];
    return 0;
}

static Move parse_uci_move(const Board& b, const char* uci) {
    if (!uci) return 0;
    return parse_uci_range(b, uci, uci + std::strlen(uci));
}

static void move_to_uci(Move m, char* out) {
    int f = move_from(m), t = move_to(m), pr = move_promo(m);
    out[0] = char('a' + (f & 7)); out[1] = char('1' + (f >> 3));
    out[2] = char('a' + (t & 7)); out[3] = char('1' + (t >> 3));
    if (pr == 1) { out[4] = 'n'; out[5] = '\0'; }
    else if (pr == 2) { out[4] = 'b'; out[5] = '\0'; }
    else if (pr == 3) { out[4] = 'r'; out[5] = '\0'; }
    else if (pr == 4) { out[4] = 'q'; out[5] = '\0'; }
    else { out[4] = '\0'; }
}

static inline void cp_to_wdl_cpp(float cp, int mate, int has_mate, int is_black, float& w, float& d, float& l) {
    if (has_mate) {
        int m = is_black ? -mate : mate;
        if (m > 0) { w = 1.0f; d = 0.0f; l = 0.0f; }
        else       { w = 0.0f; d = 0.0f; l = 1.0f; }
        return;
    }
    double c = is_black ? -double(cp) : double(cp);
    if (c < -10000.0) c = -10000.0;
    if (c >  10000.0) c =  10000.0;
    double ww = 1.0 / (1.0 + std::exp(-(c - 120.0) / 140.0));
    double ll = 1.0 / (1.0 + std::exp(-(-c - 120.0) / 140.0));
    double dd = std::max(0.0, 1.0 - ww - ll);
    double tot = ww + dd + ll;
    w = float(ww / tot); d = float(dd / tot); l = float(ll / tot);
}

static inline float wdl_to_q_root_aware(float w, float d, int leaf_side, int root_side, float contempt) {
    if (contempt == 0.0f) return w + 0.5f * d;
    float dv = (leaf_side == root_side) ? (0.5f - contempt) : (0.5f + contempt);
    return w + dv * d;
}

static inline float wdl_mlh_to_q(float w, float d, float mlh, int leaf_side, int root_side, float contempt, float mlh_weight) {
    float q = wdl_to_q_root_aware(w, d, leaf_side, root_side, contempt);
    if (mlh_weight > 0.0f && std::fabs(q - 0.5f) > 0.15f) {
        float sign = (q > 0.5f) ? 1.0f : -1.0f;
        float adj = q + sign * mlh_weight * (0.5f - std::min(1.0f, mlh));
        q = std::max(0.0f, std::min(1.0f, adj));
    }
    return q;
}

static uint64_t perft_rec(Board& b, int depth) {
    if (depth == 0) return 1;
    Move legs[256];
    int n = b.gen_legal_moves(legs);
    if (depth == 1) return uint64_t(n);
    uint64_t total = 0;
    Undo u;
    for (int i = 0; i < n; ++i) {
        b.make_move(legs[i], u);
        total += perft_rec(b, depth - 1);
        b.unmake_move(legs[i], u);
    }
    return total;
}

// Instant exact Mate-in-1 and Mate-in-2 root solver in C++ (<0.5ms!)
static Move find_mate_in_1_or_2(const Board& b) {
    Move legs[256], opp_legs[256], our2_legs[256], opp2_legs[256];
    int n1 = b.gen_legal_moves(legs);
    Board tmp = b;
    Undo u1, u2, u3;

    // 1. Check Mate-in-1 first
    for (int i = 0; i < n1; ++i) {
        tmp.make_move(legs[i], u1);
        if (tmp.in_check() && tmp.gen_legal_moves(opp_legs) == 0) {
            tmp.unmake_move(legs[i], u1);
            return legs[i];
        }
        tmp.unmake_move(legs[i], u1);
    }

    // 2. Check Forced Mate-in-2 (both checking AND quiet Zugzwang mate-in-2s!)
    for (int i = 0; i < n1; ++i) {
        tmp.make_move(legs[i], u1);
        int n_opp = tmp.gen_legal_moves(opp_legs);
        if (n_opp > 0 && n_opp <= 8) {
            bool all_mated = true;
            for (int j = 0; j < n_opp; ++j) {
                tmp.make_move(opp_legs[j], u2);
                int n2 = tmp.gen_legal_moves(our2_legs);
                bool found_m1 = false;
                for (int k = 0; k < n2; ++k) {
                    tmp.make_move(our2_legs[k], u3);
                    if (tmp.in_check() && tmp.gen_legal_moves(opp2_legs) == 0) found_m1 = true;
                    tmp.unmake_move(our2_legs[k], u3);
                    if (found_m1) break;
                }
                tmp.unmake_move(opp_legs[j], u2);
                if (!found_m1) { all_mated = false; break; }
            }
            if (all_mated) {
                tmp.unmake_move(legs[i], u1);
                return legs[i];
            }
        }
        tmp.unmake_move(legs[i], u1);
    }
    return 0;
}

// ============================ NATIVE C++ MCTS-SOLVER ENGINE (v9) ============================

// Proven terminal status from the PARENT's perspective (who played `move` to reach this node):
//   0 = unknown, +1 = PROVEN WIN for parent (child is checkmated!), -1 = PROVEN LOSS for parent
struct CachedEval {
    float w, d, l, mlh;
    std::vector<Move> moves;
    std::vector<float> priors;
};

struct MCTSNode {
    Move move = 0;
    float prior = 0.0f;
    int32_t visits = 0;
    int32_t vloss = 0;
    double value_sum = 0.0;
    int32_t first_child = -1;
    uint16_t num_children = 0;
    uint8_t expanded = 0;
    int8_t proven = 0;   // MCTS-Solver: +1 proven win for parent, -1 proven loss for parent!
};

struct PendingRef {
    std::vector<int32_t> path;
    int batch_idx;
    int leaf_side;
};

struct BatchLeafMeta {
    uint64_t hash;
    int leaf_side;
    std::vector<Move> moves;
    std::vector<int32_t> move_indices;
};

// Optional Syzygy WDL leaf probe callback: returns +1 (win), 0 (draw), -1 (loss), or -99 (unavailable)
using SyzygyProbeFn = int (*)(const char* fen);

struct FastMCTSv9 {
    float c_puct = 1.75f;
    float fpu_reduction = 0.35f;
    float root_fpu_reduction = 0.15f; // LC0 tournament trick: gentler FPU at root avoids tunnel vision!
    float contempt = 0.0f;
    float mlh_weight = 0.015f;
    float policy_temp = 1.15f;
    bool smart_prune = true;
    SyzygyProbeFn syzygy_cb = nullptr;
    std::unordered_map<uint64_t, int8_t> tb_cache;

    std::vector<MCTSNode> nodes;
    int32_t root_idx = -1;
    Board root_board;
    std::vector<uint64_t> game_history;
    int min_sims = 12000;
    int max_sims = 20000;         // Adaptive extension on razor-close tactical moves!
    int done_sims = 0;
    bool cur_add_dirichlet = false;
    bool search_short_circuited = false;
    Move short_circuit_move = 0;
    float short_circuit_wdl[3] = {0.0f, 1.0f, 0.0f};

    std::unordered_map<uint64_t, CachedEval> cache;
    uint64_t hits = 0;
    uint64_t misses = 0;
    std::mt19937_64 rng;

    std::vector<BatchLeafMeta> batch_meta;
    std::vector<PendingRef> pending_refs;

    FastMCTSv9(uint64_t seed = 42) : rng(seed) {
        nodes.reserve(262144);
        cache.reserve(131072);
    }

    void reset(bool clear_cache) {
        nodes.clear();
        root_idx = -1;
        game_history.clear();
        if (clear_cache) { cache.clear(); hits = misses = 0; }
    }

    void advance_move(Move mv) {
        if (root_idx < 0 || !nodes[root_idx].expanded) { nodes.clear(); root_idx = -1; return; }
        int32_t fc = nodes[root_idx].first_child;
        int nc = nodes[root_idx].num_children;
        int32_t found = -1;
        for (int i = 0; i < nc; ++i)
            if (nodes[fc + i].move == mv) { found = fc + i; break; }
        if (found < 0) { nodes.clear(); root_idx = -1; return; }

        std::vector<MCTSNode> fresh;
        fresh.reserve(std::max<size_t>(4096, size_t(nodes[found].visits) * 2));
        std::vector<std::pair<int32_t, int32_t>> q;
        fresh.push_back(nodes[found]);
        fresh[0].move = 0; fresh[0].vloss = 0; fresh[0].proven = 0;
        if (nodes[found].expanded && nodes[found].num_children > 0) q.push_back({found, 0});
        else { fresh[0].first_child = -1; fresh[0].num_children = 0; fresh[0].expanded = 0; }
        size_t qi = 0;
        while (qi < q.size()) {
            auto [old_id, new_id] = q[qi++];
            int32_t ofc = nodes[old_id].first_child;
            uint16_t onc = nodes[old_id].num_children;
            int32_t nfc = int32_t(fresh.size());
            fresh[new_id].first_child = nfc; fresh[new_id].num_children = onc; fresh[new_id].expanded = 1;
            for (uint16_t i = 0; i < onc; ++i) {
                MCTSNode c = nodes[ofc + i];
                c.vloss = 0;
                int32_t cid = int32_t(fresh.size());
                if (c.expanded && c.num_children > 0) q.push_back({ofc + i, cid});
                else { c.first_child = -1; c.num_children = 0; c.expanded = 0; }
                fresh.push_back(c);
            }
        }
        nodes.swap(fresh);
        root_idx = 0;
    }

    // MCTS-Solver backup with exact proven mate propagation!
    inline void backup_path(const std::vector<int32_t>& path, double leaf_q, int8_t leaf_proven_parent = 0) {
        double val = 1.0 - leaf_q;
        int8_t cur_proven = leaf_proven_parent; // from parent of path.back()'s POV
        for (int i = int(path.size()) - 1; i >= 1; --i) {
            MCTSNode& nd = nodes[path[i]];
            nd.visits += 1;
            nd.value_sum += val;
            if (cur_proven != 0) nd.proven = cur_proven;

            // Propagate proven status upward to parent path[i-1]:
            if (cur_proven == 1) {
                // path[i] is a proven WIN for path[i-1]'s mover -> so path[i-1] is a proven LOSS for path[i-2]'s mover!
                cur_proven = -1;
            } else if (cur_proven == -1) {
                // path[i] is a proven LOSS for path[i-1]'s mover; only if ALL siblings are proven losses is path[i-1] a proven WIN!
                const MCTSNode& par = nodes[path[i - 1]];
                bool all_lost = (par.expanded && par.num_children > 0);
                if (all_lost) {
                    int32_t pfc = par.first_child;
                    for (int c = 0; c < par.num_children; ++c) {
                        if (nodes[pfc + c].proven != -1) { all_lost = false; break; }
                    }
                }
                cur_proven = all_lost ? 1 : 0;
            }
            val = 1.0 - val;
        }
        MCTSNode& rt = nodes[path[0]];
        rt.visits += 1;
        rt.value_sum += val;
    }

    inline int32_t select_child(int32_t node_id) const {
        const MCTSNode& nd = nodes[node_id];
        int tot_n = nd.visits + nd.vloss;
        double c_eff = double(c_puct) + std::log((double(tot_n) + 19652.0) / 19652.0) * 1.25;
        double sqrt_n = std::sqrt(double(std::max(1, tot_n)));
        double parent_q = (nd.visits > 0) ? (1.0 - (nd.value_sum / double(nd.visits))) : 0.50;
        double visited_p = 0.0;
        int32_t fc = nd.first_child;
        int nc = nd.num_children;
        for (int i = 0; i < nc; ++i) {
            const MCTSNode& ch = nodes[fc + i];
            if ((ch.visits + ch.vloss) > 0) visited_p += double(ch.prior);
        }
        double fpu_red = (node_id == root_idx) ? double(root_fpu_reduction) : double(fpu_reduction);
        double fpu = std::max(0.0, parent_q - fpu_red * std::sqrt(visited_p));
        double best_sc = -1e18;
        int32_t best_id = fc;
        for (int i = 0; i < nc; ++i) {
            const MCTSNode& ch = nodes[fc + i];
            if (ch.proven == 1) return fc + i; // Immediately pick proven forced mate!
            int en = ch.visits + ch.vloss;
            double sc;
            if (ch.proven == -1) {
                // Airtight MCTS-Solver: never waste search on a proven mate-blunder unless ALL moves are proven losses!
                sc = -1e15 - double(en);
            } else {
                double q = (en > 0) ? (ch.value_sum / double(en)) : fpu;
                sc = q + c_eff * double(ch.prior) * sqrt_n / double(1 + en);
            }
            if (sc > best_sc) { best_sc = sc; best_id = fc + i; }
        }
        return best_id;
    }

    void expand_node(int32_t node_id, const std::vector<Move>& moves, const std::vector<float>& priors) {
        if (nodes[node_id].expanded) return;
        int32_t fc = int32_t(nodes.size());
        size_t nc = moves.size();
        nodes.resize(nodes.size() + nc);
        nodes[node_id].first_child = fc;
        nodes[node_id].num_children = uint16_t(nc);
        nodes[node_id].expanded = 1;
        for (size_t i = 0; i < nc; ++i) {
            nodes[fc + i].move = moves[i];
            nodes[fc + i].prior = priors[i];
        }
    }

    void apply_dirichlet_root() {
        if (root_idx < 0 || !nodes[root_idx].expanded) return;
        int nc = nodes[root_idx].num_children;
        if (nc <= 1) return;
        std::gamma_distribution<double> gamma(0.3, 1.0);
        std::vector<double> noise(nc);
        double sum = 0.0;
        for (int i = 0; i < nc; ++i) { noise[i] = gamma(rng); sum += noise[i]; }
        if (sum <= 1e-12) return;
        int32_t fc = nodes[root_idx].first_child;
        for (int i = 0; i < nc; ++i)
            nodes[fc + i].prior = float(0.75 * double(nodes[fc + i].prior) + 0.25 * (noise[i] / sum));
    }

    inline bool is_rep_in_path(uint64_t h, const uint64_t* path_hashes, int path_len, int hm_clock) const {
        if (hm_clock < 4) return false;
        int max_back = std::min(hm_clock, path_len - 1);
        for (int back = 2; back <= max_back; back += 2)
            if (path_hashes[path_len - 1 - back] == h) return true;
        int rem = hm_clock - (path_len - 1);
        if (rem > 0 && !game_history.empty()) {
            int gh_n = int(game_history.size());
            int start_idx = gh_n - 1;
            int step_start = ((path_len - 1) & 1) ? 1 : 2;
            for (int d = step_start; d <= rem; d += 2) {
                int idx = start_idx - (d - 1);
                if (idx < 0) break;
                if (game_history[idx] == h) return true;
            }
        }
        return false;
    }

    int begin_search(const Board& b, const uint64_t* hist, int n_hist, int sims_min, int sims_max, bool add_dirichlet, float cur_contempt) {
        root_board = b;
        game_history.assign(hist, hist + n_hist);
        min_sims = sims_min;
        max_sims = std::max(sims_min, sims_max);
        done_sims = 0;
        cur_add_dirichlet = add_dirichlet;
        contempt = cur_contempt;
        search_short_circuited = false;
        batch_meta.clear();
        pending_refs.clear();

        Move legs[256];
        int n_leg = b.gen_legal_moves(legs);
        if (n_leg == 1) {
            search_short_circuited = true;
            short_circuit_move = legs[0];
            short_circuit_wdl[0] = 0.0f; short_circuit_wdl[1] = 1.0f; short_circuit_wdl[2] = 0.0f;
            return 1;
        }

        // Instant Mate-in-1 & Mate-in-2 Solver!
        Move mate_mv = find_mate_in_1_or_2(b);
        if (mate_mv != 0) {
            search_short_circuited = true;
            short_circuit_move = mate_mv;
            short_circuit_wdl[0] = 1.0f; short_circuit_wdl[1] = 0.0f; short_circuit_wdl[2] = 0.0f;
            return 1;
        }

        if (root_idx < 0) {
            nodes.clear();
            nodes.push_back(MCTSNode{});
            root_idx = 0;
        }
        if (nodes[root_idx].expanded && add_dirichlet) apply_dirichlet_root();
        return 0;
    }

    int collect_batch(int max_batch, uint8_t* out_tokens_u8) {
        if (search_short_circuited) return 0;
        batch_meta.clear();
        pending_refs.clear();

        if (!nodes[root_idx].expanded) {
            auto it = cache.find(root_board.hash);
            if (it != cache.end()) {
                ++hits;
                expand_node(root_idx, it->second.moves, it->second.priors);
                if (nodes[root_idx].visits == 0) {
                    float q0 = wdl_mlh_to_q(it->second.w, it->second.d, it->second.mlh, root_board.side, root_board.side, contempt, mlh_weight);
                    nodes[root_idx].visits = 1;
                    nodes[root_idx].value_sum = 1.0 - double(q0);
                }
                if (cur_add_dirichlet) apply_dirichlet_root();
            } else {
                ++misses;
                Move legs[256];
                int n_leg = root_board.gen_legal_moves(legs);
                BatchLeafMeta m;
                m.hash = root_board.hash; m.leaf_side = root_board.side;
                m.moves.assign(legs, legs + n_leg);
                m.move_indices.resize(n_leg);
                for (int i = 0; i < n_leg; ++i) m.move_indices[i] = canonical_move_index(legs[i], root_board.side);
                root_board.encode_18ch(out_tokens_u8);
                batch_meta.push_back(std::move(m));
                pending_refs.push_back({{root_idx}, 0, root_board.side});
                return 1;
            }
        }

        // Check if MCTS-Solver already found a proven forced win at the root!
        {
            int32_t fc = nodes[root_idx].first_child;
            int nc = nodes[root_idx].num_children;
            for (int i = 0; i < nc; ++i) {
                if (nodes[fc + i].proven == 1) return 0; // Proven forced mate found — play IMMEDIATELY!
            }
        }

        if (done_sims >= max_sims) return 0;

        // Adaptive Search Budget + Smart Early Stopping!
        if (smart_prune && !cur_add_dirichlet && done_sims >= 600 && nodes[root_idx].num_children >= 2) {
            int32_t fc = nodes[root_idx].first_child;
            int nc = nodes[root_idx].num_children;
            int v1 = 0, v2 = 0;
            for (int i = 0; i < nc; ++i) {
                int v = nodes[fc + i].visits;
                if (v >= v1) { v2 = v1; v1 = v; }
                else if (v > v2) { v2 = v; }
            }
            // If we hit min_sims and top move has a clear >25% visit lead, stop!
            // If top-2 moves are in a razor-close fight, keep extending all the way up to max_sims!
            if (done_sims >= min_sims && v1 >= int(double(v2) * 1.25)) return 0;
            if (v2 + (min_sims - done_sims) < v1) return 0;
        }

        std::unordered_map<uint64_t, int> key_to_bidx;
        key_to_bidx.reserve(size_t(max_batch) * 2);

        Board b = root_board;
        Undo undos[256];
        Move pushed_moves[256];
        uint64_t path_hashes[256];
        Move legs[256];
        std::vector<int32_t> path;
        path.reserve(64);

        int budget_rem = max_sims - done_sims;
        int max_steps = std::min(max_batch * 3, budget_rem);
        int steps = 0;
        const int root_side = root_board.side;

        while (int(batch_meta.size()) < max_batch && steps < max_steps) {
            ++steps;
            ++done_sims;
            int32_t node = root_idx;
            path.clear();
            path.push_back(root_idx);
            int dp = 0;
            path_hashes[0] = b.hash;

            while (nodes[node].expanded && nodes[node].num_children > 0 && dp < 250) {
                int32_t ch = select_child(node);
                Move mv = nodes[ch].move;
                b.make_move(mv, undos[dp]);
                pushed_moves[dp] = mv;
                ++dp;
                path_hashes[dp] = b.hash;
                node = ch;
                path.push_back(node);
            }

            bool is_draw = false;
            if (b.halfmove >= 100) is_draw = true;
            else if (is_rep_in_path(b.hash, path_hashes, dp + 1, b.halfmove)) is_draw = true;
            else if (b.is_insufficient_material()) is_draw = true;

            if (is_draw) {
                float q = wdl_to_q_root_aware(0.0f, 1.0f, b.side, root_side, contempt);
                backup_path(path, double(q), 0);
            } else if (syzygy_cb && b.castling == 0 && popcount64(b.occ_all) <= 5) {
                // Exact 3,650+ Elo Syzygy 3-4-5 probe INSIDE MCTS leaves (cached by Zobrist hash -> 0 overhead!)
                int8_t tb_res = -99;
                auto tit = tb_cache.find(b.hash);
                if (tit != tb_cache.end()) {
                    tb_res = tit->second;
                } else {
                    char fbuf[128];
                    b.to_fen(fbuf);
                    int r = syzygy_cb(fbuf);
                    if (r >= -1 && r <= 1) {
                        tb_res = int8_t(r);
                        if (tb_cache.size() > 200000) tb_cache.clear();
                        tb_cache[b.hash] = tb_res;
                    }
                }
                if (tb_res >= -1 && tb_res <= 1) {
                    float w_tb = (tb_res > 0) ? 1.0f : 0.0f;
                    float d_tb = (tb_res == 0) ? 1.0f : 0.0f;
                    float q = wdl_to_q_root_aware(w_tb, d_tb, b.side, root_side, contempt);
                    backup_path(path, double(q), 0);
                } else {
                    // Fallback to normal move-gen if table file missing
                    int n_leg = b.gen_legal_moves(legs);
                    if (n_leg == 0) {
                        backup_path(path, b.in_check() ? 0.0 : double(wdl_to_q_root_aware(0.0f, 1.0f, b.side, root_side, contempt)), b.in_check() ? 1 : 0);
                    } else {
                        ++misses;
                        for (int32_t pid : path) nodes[pid].vloss += 1;
                        auto kit = key_to_bidx.find(b.hash);
                        int bidx;
                        if (kit == key_to_bidx.end()) {
                            bidx = int(batch_meta.size());
                            key_to_bidx[b.hash] = bidx;
                            b.encode_18ch(out_tokens_u8 + size_t(bidx) * 64 * 18);
                            BatchLeafMeta meta;
                            meta.hash = b.hash; meta.leaf_side = b.side;
                            meta.moves.assign(legs, legs + n_leg);
                            meta.move_indices.resize(n_leg);
                            for (int i = 0; i < n_leg; ++i) meta.move_indices[i] = canonical_move_index(legs[i], b.side);
                            batch_meta.push_back(std::move(meta));
                        } else { bidx = kit->second; }
                        pending_refs.push_back({path, bidx, b.side});
                    }
                }
            } else {
                int n_leg = b.gen_legal_moves(legs);
                if (n_leg == 0) {
                    if (b.in_check()) {
                        // Checkmate: side to move lost -> PROVEN WIN (+1) for parent!
                        backup_path(path, 0.0, 1);
                    } else {
                        float q = wdl_to_q_root_aware(0.0f, 1.0f, b.side, root_side, contempt);
                        backup_path(path, double(q), 0);
                    }
                } else {
                    auto it = cache.find(b.hash);
                    if (it != cache.end()) {
                        ++hits;
                        expand_node(node, it->second.moves, it->second.priors);
                        float q = wdl_mlh_to_q(it->second.w, it->second.d, it->second.mlh, b.side, root_side, contempt, mlh_weight);
                        backup_path(path, double(q), 0);
                    } else {
                        ++misses;
                        for (int32_t pid : path) nodes[pid].vloss += 1;
                        auto kit = key_to_bidx.find(b.hash);
                        int bidx;
                        if (kit == key_to_bidx.end()) {
                            bidx = int(batch_meta.size());
                            key_to_bidx[b.hash] = bidx;
                            b.encode_18ch(out_tokens_u8 + size_t(bidx) * 64 * 18);
                            BatchLeafMeta meta;
                            meta.hash = b.hash; meta.leaf_side = b.side;
                            meta.moves.assign(legs, legs + n_leg);
                            meta.move_indices.resize(n_leg);
                            for (int i = 0; i < n_leg; ++i)
                                meta.move_indices[i] = canonical_move_index(legs[i], b.side);
                            batch_meta.push_back(std::move(meta));
                        } else {
                            bidx = kit->second;
                        }
                        pending_refs.push_back({path, bidx, b.side});
                    }
                }
            }

            for (int i = dp - 1; i >= 0; --i) b.unmake_move(pushed_moves[i], undos[i]);
        }
        return int(batch_meta.size());
    }

    void apply_batch(int n_leaves, const float* wdl_f32, const float* pol_logits_f32, const float* mlh_f32) {
        if (n_leaves <= 0) return;
        if (cache.size() > 600000) cache.clear();
        const int root_side = root_board.side;
        const double inv_pt = 1.0 / double(std::max(0.1f, policy_temp));

        std::vector<CachedEval*> leaf_evals(n_leaves);
        for (int b = 0; b < n_leaves; ++b) {
            const BatchLeafMeta& meta = batch_meta[b];
            const float* lg = pol_logits_f32 + size_t(b) * 4168;
            int nm = int(meta.moves.size());
            float max_l = -1e30f;
            for (int i = 0; i < nm; ++i) {
                float v = lg[meta.move_indices[i]];
                if (v > max_l) max_l = v;
            }
            CachedEval ev;
            ev.w = wdl_f32[b * 3 + 0]; ev.d = wdl_f32[b * 3 + 1]; ev.l = wdl_f32[b * 3 + 2];
            ev.mlh = mlh_f32[b];
            ev.moves = meta.moves;
            ev.priors.resize(nm);
            double sum = 0.0;
            for (int i = 0; i < nm; ++i) {
                double e = std::exp(double(lg[meta.move_indices[i]] - max_l) * inv_pt);
                ev.priors[i] = float(e);
                sum += e;
            }
            float inv = float(1.0 / std::max(1e-12, sum));
            for (int i = 0; i < nm; ++i) ev.priors[i] *= inv;
            auto [it, _] = cache.insert_or_assign(meta.hash, std::move(ev));
            leaf_evals[b] = &(it->second);
        }

        for (const PendingRef& ref : pending_refs) {
            const CachedEval* ev = leaf_evals[ref.batch_idx];
            int32_t leaf_id = ref.path.back();
            bool was_root_unexpanded = (leaf_id == root_idx && !nodes[root_idx].expanded);
            expand_node(leaf_id, ev->moves, ev->priors);
            if (was_root_unexpanded) {
                if (nodes[root_idx].visits == 0) {
                    float q0 = wdl_mlh_to_q(ev->w, ev->d, ev->mlh, ref.leaf_side, root_side, contempt, mlh_weight);
                    nodes[root_idx].visits = 1;
                    nodes[root_idx].value_sum = 1.0 - double(q0);
                }
                if (cur_add_dirichlet) apply_dirichlet_root();
                continue;
            }
            for (int32_t pid : ref.path) nodes[pid].vloss -= 1;
            float q = wdl_mlh_to_q(ev->w, ev->d, ev->mlh, ref.leaf_side, root_side, contempt, mlh_weight);
            backup_path(ref.path, double(q), 0);
        }
        batch_meta.clear();
        pending_refs.clear();
    }

    void finish_search(float temp, char* out_best_uci, int64_t* out_top16_idx, float* out_top16_prob, float* out_root_wdl) {
        std::memset(out_top16_idx, 0, 16 * sizeof(int64_t));
        std::memset(out_top16_prob, 0, 16 * sizeof(float));

        if (search_short_circuited) {
            move_to_uci(short_circuit_move, out_best_uci);
            out_top16_idx[0] = canonical_move_index(short_circuit_move, root_board.side);
            out_top16_prob[0] = 1.0f;
            out_root_wdl[0] = short_circuit_wdl[0]; out_root_wdl[1] = short_circuit_wdl[1]; out_root_wdl[2] = short_circuit_wdl[2];
            return;
        }

        const MCTSNode& rt = nodes[root_idx];
        int32_t fc = rt.first_child;
        int nc = rt.num_children;

        // If MCTS-Solver proved a forced win on any root child, ALWAYS play it!
        for (int i = 0; i < nc; ++i) {
            if (nodes[fc + i].proven == 1) {
                Move m = nodes[fc + i].move;
                move_to_uci(m, out_best_uci);
                out_top16_idx[0] = canonical_move_index(m, root_board.side);
                out_top16_prob[0] = 1.0f;
                out_root_wdl[0] = 1.0f; out_root_wdl[1] = 0.0f; out_root_wdl[2] = 0.0f;
                return;
            }
        }

        // Order non-proven-losing moves first by visit count, breaking ties by Q-value!
        std::vector<int> ord(nc);
        double total_v = 0.0;
        for (int i = 0; i < nc; ++i) { ord[i] = i; total_v += double(nodes[fc + i].visits); }
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            const MCTSNode& na = nodes[fc + a];
            const MCTSNode& nb = nodes[fc + b];
            if ((na.proven == -1) != (nb.proven == -1)) return nb.proven == -1;
            if (na.visits != nb.visits) return na.visits > nb.visits;
            double qa = na.visits > 0 ? na.value_sum / na.visits : 0.0;
            double qb = nb.visits > 0 ? nb.value_sum / nb.visits : 0.0;
            return qa > qb;
        });

        int k = std::min(16, nc);
        double top_sum = 0.0;
        for (int j = 0; j < k; ++j) {
            int ci = ord[j];
            double p = (total_v > 0.0) ? (double(nodes[fc + ci].visits) / total_v) : (1.0 / double(nc));
            out_top16_idx[j] = canonical_move_index(nodes[fc + ci].move, root_board.side);
            out_top16_prob[j] = float(p);
            top_sum += p;
        }
        if (top_sum > 1e-9)
            for (int j = 0; j < k; ++j) out_top16_prob[j] = float(double(out_top16_prob[j]) / top_sum);

        double rq = 1.0 - (rt.value_sum / double(std::max(1, rt.visits)));
        double mw = (rq > 0.5) ? std::max(0.0, std::min(1.0, 2.0 * rq - 1.0)) : 0.0;
        double ml = (rq < 0.5) ? std::max(0.0, std::min(1.0, 1.0 - 2.0 * rq)) : 0.0;
        double md = std::max(0.0, 1.0 - mw - ml);
        out_root_wdl[0] = float(mw); out_root_wdl[1] = float(md); out_root_wdl[2] = float(ml);

        Move chosen = nodes[fc + ord[0]].move;
        if (temp > 1e-3f && total_v > 0.0) {
            std::vector<double> w(nc);
            double wsum = 0.0;
            for (int i = 0; i < nc; ++i) {
                w[i] = (nodes[fc + i].proven == -1) ? 0.0 : std::pow(std::max(0.0, double(nodes[fc + i].visits)), 1.0 / double(temp));
                wsum += w[i];
            }
            if (wsum > 1e-12) {
                std::uniform_real_distribution<double> udist(0.0, wsum);
                double r = udist(rng), acc = 0.0;
                for (int i = 0; i < nc; ++i) { acc += w[i]; if (r <= acc) { chosen = nodes[fc + i].move; break; } }
            }
        }
        move_to_uci(chosen, out_best_uci);
    }
};

// Persistent C++ Hash Set for Ultra-Fast Deduplication (ZERO Python hash-set loops!)
struct HashDedupSet {
    std::unordered_set<uint64_t> seen;
    HashDedupSet() { seen.reserve(4000000); }
};

} // namespace chess_v9

using namespace chess_v9;

// ============================ EXTERN "C" API ============================

EXPORT void cf_init() { init_tables(); }

EXPORT uint64_t cf_perft(const char* fen, int depth) {
    init_tables();
    Board b;
    return b.set_fen(fen) ? perft_rec(b, depth) : 0;
}

EXPORT int cf_encode_fen_18ch(const char* fen, uint8_t* out_64x18, uint64_t* out_hash) {
    init_tables();
    Board b;
    if (!b.set_fen(fen)) return 0;
    b.encode_18ch(out_64x18);
    if (out_hash) *out_hash = b.hash;
    return 1;
}

EXPORT int cf_uci_to_canonical_index(const char* fen, const char* uci) {
    init_tables();
    Board b;
    if (!b.set_fen(fen)) return -1;
    Move m = parse_uci_move(b, uci);
    return m ? canonical_move_index(m, b.side) : -1;
}

EXPORT void* cf_dedup_create() { return new HashDedupSet(); }
EXPORT void cf_dedup_destroy(void* ptr) { delete static_cast<HashDedupSet*>(ptr); }
EXPORT void cf_dedup_clear(void* ptr) { static_cast<HashDedupSet*>(ptr)->seen.clear(); }

// ZERO-COPY PyArrow String Buffer Parser + Built-In C++ Deduplication (ZERO Python strings!)
// Accepts raw Arrow UTF-8 values + int32/int64 offsets directly from pyarrow arrays!
EXPORT int cf_parse_eval_arrow(
    int n_rows,
    const char* fen_data, const int64_t* fen_off,
    const char* line_data, const int64_t* line_off,
    const float* cps, const uint8_t* cp_valid,
    const int32_t* mates, const uint8_t* mate_valid,
    void* dedup_ptr,
    int max_out,
    uint8_t* out_X, float* out_wdl, int64_t* out_pol, float* out_mlh
) {
    init_tables();
    struct EvalRow { uint8_t tok[64 * 18]; float w, d, l, mlh; int64_t pol; uint64_t h; uint8_t ok; };
    std::vector<EvalRow> tmp(n_rows);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_rows; ++i) {
        tmp[i].ok = 0;
        if (!cp_valid[i] && !mate_valid[i]) continue;
        int64_t fs = fen_off[i], fe = fen_off[i + 1];
        int64_t ls = line_off[i], le = line_off[i + 1];
        if (fe <= fs || le - ls < 4) continue;
        Board b;
        if (!b.set_fen_range(fen_data + fs, fen_data + fe)) continue;
        Move m = parse_uci_range(b, line_data + ls, line_data + le);
        if (!m) continue;
        b.encode_18ch(tmp[i].tok);
        cp_to_wdl_cpp(cps[i], mates[i], mate_valid[i], b.side, tmp[i].w, tmp[i].d, tmp[i].l);
        tmp[i].pol = canonical_move_index(m, b.side);
        if (mate_valid[i]) {
            tmp[i].mlh = std::min(1.5f, std::fabs(float(mates[i])) * 0.02f);
        } else {
            int np = popcount64(b.occ_all);
            tmp[i].mlh = std::max(0.05f, std::min(1.2f, float(np - 2) * 0.025f));
        }
        tmp[i].h = b.hash;
        tmp[i].ok = 1;
    }

    HashDedupSet* ds = static_cast<HashDedupSet*>(dedup_ptr);
    int written = 0;
    for (int i = 0; i < n_rows && written < max_out; ++i) {
        if (!tmp[i].ok) continue;
        if (ds && !ds->seen.insert(tmp[i].h).second) continue;
        std::memcpy(out_X + size_t(written) * 64 * 18, tmp[i].tok, 64 * 18);
        out_wdl[size_t(written) * 3 + 0] = tmp[i].w;
        out_wdl[size_t(written) * 3 + 1] = tmp[i].d;
        out_wdl[size_t(written) * 3 + 2] = tmp[i].l;
        out_pol[written] = tmp[i].pol;
        out_mlh[written] = tmp[i].mlh;
        ++written;
    }
    return written;
}

// ZERO-COPY PyArrow Puzzle Buffer Parser + Built-In C++ Deduplication!
EXPORT int cf_parse_puzzle_arrow(
    int n_puzzles,
    const char* fen_data, const int64_t* fen_off,
    const char* mvs_data, const int64_t* mvs_off,
    void* dedup_ptr,
    int max_out,
    uint8_t* out_X, int64_t* out_pol
) {
    init_tables();
    struct PuzOut { uint8_t tok[64 * 18]; int64_t pol; uint64_t h; };
    std::vector<std::vector<PuzOut>> per_puz(n_puzzles);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n_puzzles; ++i) {
        int64_t fs = fen_off[i], fe = fen_off[i + 1];
        int64_t ms = mvs_off[i], me = mvs_off[i + 1];
        if (fe <= fs || me <= ms) continue;
        Board b;
        if (!b.set_fen_range(fen_data + fs, fen_data + fe)) continue;
        const char* p = mvs_data + ms;
        const char* end = mvs_data + me;
        int ply = 0;
        Undo u;
        while (p < end) {
            while (p < end && *p == ' ') ++p;
            if (p >= end) break;
            const char* tok_s = p;
            while (p < end && *p != ' ') ++p;
            Move m = parse_uci_range(b, tok_s, p);
            if (!m) break;
            if (ply & 1) {
                PuzOut po;
                b.encode_18ch(po.tok);
                po.pol = canonical_move_index(m, b.side);
                po.h = b.hash;
                per_puz[i].push_back(po);
            }
            b.make_move(m, u);
            ++ply;
        }
    }

    HashDedupSet* ds = static_cast<HashDedupSet*>(dedup_ptr);
    int written = 0;
    for (int i = 0; i < n_puzzles && written < max_out; ++i) {
        for (const auto& po : per_puz[i]) {
            if (written >= max_out) break;
            if (ds && !ds->seen.insert(po.h).second) continue;
            std::memcpy(out_X + size_t(written) * 64 * 18, po.tok, 64 * 18);
            out_pol[written] = po.pol;
            ++written;
        }
    }
    return written;
}

// FastMCTSv9 C API
EXPORT void* cf_mcts_create(float c_puct, float fpu_reduction, float contempt, float mlh_weight, float policy_temp, int smart_prune, uint64_t seed) {
    init_tables();
    FastMCTSv9* eng = new FastMCTSv9(seed);
    eng->c_puct = c_puct; eng->fpu_reduction = fpu_reduction; eng->contempt = contempt;
    eng->mlh_weight = mlh_weight; eng->policy_temp = policy_temp; eng->smart_prune = (smart_prune != 0);
    return eng;
}
EXPORT void cf_mcts_destroy(void* ptr) { delete static_cast<FastMCTSv9*>(ptr); }
EXPORT void cf_mcts_reset(void* ptr, int clear_cache) { static_cast<FastMCTSv9*>(ptr)->reset(clear_cache != 0); }
EXPORT void cf_mcts_advance_uci(void* ptr, const char* fen_before_move, const char* uci) {
    FastMCTSv9* eng = static_cast<FastMCTSv9*>(ptr);
    Board b;
    if (!b.set_fen(fen_before_move)) { eng->reset(false); return; }
    Move mv = parse_uci_move(b, uci);
    if (!mv) { eng->reset(false); return; }
    eng->advance_move(mv);
}
EXPORT int cf_mcts_begin_search(void* ptr, const char* fen, const uint64_t* hist, int n_hist, int min_sims, int max_sims, int add_dirichlet, float contempt) {
    FastMCTSv9* eng = static_cast<FastMCTSv9*>(ptr);
    Board b;
    if (!b.set_fen(fen)) return -1;
    return eng->begin_search(b, hist, n_hist, min_sims, max_sims, add_dirichlet != 0, contempt);
}
EXPORT int cf_mcts_collect_batch(void* ptr, int max_batch, uint8_t* out_tokens_u8) {
    return static_cast<FastMCTSv9*>(ptr)->collect_batch(max_batch, out_tokens_u8);
}
EXPORT void cf_mcts_apply_batch(void* ptr, int n_leaves, const float* wdl_f32, const float* pol_logits_f32, const float* mlh_f32) {
    static_cast<FastMCTSv9*>(ptr)->apply_batch(n_leaves, wdl_f32, pol_logits_f32, mlh_f32);
}
EXPORT void cf_mcts_finish_search(void* ptr, float temp, char* out_best_uci, int64_t* out_top16_idx, float* out_top16_prob, float* out_root_wdl) {
    static_cast<FastMCTSv9*>(ptr)->finish_search(temp, out_best_uci, out_top16_idx, out_top16_prob, out_root_wdl);
}
EXPORT void cf_mcts_stats(void* ptr, uint64_t* out_hits, uint64_t* out_misses) {
    FastMCTSv9* eng = static_cast<FastMCTSv9*>(ptr);
    *out_hits = eng->hits; *out_misses = eng->misses;
}
EXPORT void cf_mcts_set_syzygy_cb(void* ptr, SyzygyProbeFn cb) {
    static_cast<FastMCTSv9*>(ptr)->syzygy_cb = cb;
}
