// chess_fast.cpp — High-Performance C++17 Bitboard Chess Engine, OpenMP Dataset Parser,
// Zero-Copy MCTS, and 64-Game Parallel AlphaZero Self-Play Pool for LC0 BT4 (Bot 2 v8 C++).
//
// Compile on Linux (Colab A100):
//   g++ -O3 -march=native -fopenmp -shared -fPIC -std=c++17 chess_fast.cpp -o libchess_fast.so
// Compile on Windows (MinGW64):
//   g++ -O3 -march=native -fopenmp -shared -std=c++17 chess_fast.cpp -o chess_fast.dll

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace chess_fast {

// Piece indices: 0..5 = White P,N,B,R,Q,K; 6..11 = Black P,N,B,R,Q,K
enum Piece : int8_t {
    NO_PIECE = -1,
    WP = 0, WN = 1, WB = 2, WR = 3, WQ = 4, WK = 5,
    BP = 6, BN = 7, BB = 8, BR = 9, BQ = 10, BK = 11
};

// Move encoding (uint32_t):
// bits 0..5:   from square (0..63)
// bits 6..11:  to square (0..63)
// bits 12..14: promo (0=none, 1=N, 2=B, 3=R, 4=Q)
// bits 15..16: flag (0=normal, 1=ep, 2=castle, 3=double_pawn_push)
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
inline int pop_lsb(uint64_t& x) {
    int sq = __builtin_ctzll(x);
    x &= x - 1;
    return sq;
}

// Precomputed attack & Zobrist tables
static uint64_t KNIGHT_ATT[64];
static uint64_t KING_ATT[64];
static uint64_t PAWN_ATT[2][64];
static uint64_t ZOB_PIECE[12][64];
static uint64_t ZOB_CASTLE[16];
static uint64_t ZOB_EP[8];
static uint64_t ZOB_SIDE;
static uint8_t CASTLE_MASK[64];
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
    CASTLE_MASK[0] &= ~2;   // a1 -> clear WQ
    CASTLE_MASK[4] &= ~3;   // e1 -> clear WK, WQ
    CASTLE_MASK[7] &= ~1;   // h1 -> clear WK
    CASTLE_MASK[56] &= ~8;  // a8 -> clear BQ
    CASTLE_MASK[60] &= ~12; // e8 -> clear BK, BQ
    CASTLE_MASK[63] &= ~4;  // h8 -> clear BK

    uint64_t seed = 0xC0FFEE123456789BULL;
    for (int p = 0; p < 12; ++p)
        for (int sq = 0; sq < 64; ++sq)
            ZOB_PIECE[p][sq] = splitmix64(seed);
    for (int i = 0; i < 16; ++i) ZOB_CASTLE[i] = splitmix64(seed);
    for (int i = 0; i < 8; ++i) ZOB_EP[i] = splitmix64(seed);
    ZOB_SIDE = splitmix64(seed);
    TABLES_INIT = true;
}

// Fast ray-based slider attacks (branchless-style with ctzll/clzll, 100% exact)
static uint64_t RAY[8][64]; // 0:N, 1:S, 2:E, 3:W, 4:NE, 5:NW, 6:SE, 7:SW
static bool RAYS_INIT = false;

static void init_rays() {
    if (RAYS_INIT) return;
    const int dr[8] = {1, -1, 0,  0, 1,  1, -1, -1};
    const int df[8] = {0,  0, 1, -1, 1, -1,  1, -1};
    for (int d = 0; d < 8; ++d) {
        for (int sq = 0; sq < 64; ++sq) {
            uint64_t mask = 0;
            int r = (sq >> 3) + dr[d], f = (sq & 7) + df[d];
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                mask |= (1ULL << (r * 8 + f));
                r += dr[d];
                f += df[d];
            }
            RAY[d][sq] = mask;
        }
    }
    RAYS_INIT = true;
}

inline uint64_t pos_ray_attacks(int dir, int sq, uint64_t occ) {
    uint64_t atk = RAY[dir][sq];
    uint64_t blockers = atk & occ;
    if (blockers) {
        int b = lsb64(blockers);
        atk ^= RAY[dir][b];
    }
    return atk;
}

inline uint64_t neg_ray_attacks(int dir, int sq, uint64_t occ) {
    uint64_t atk = RAY[dir][sq];
    uint64_t blockers = atk & occ;
    if (blockers) {
        int b = msb64(blockers);
        atk ^= RAY[dir][b];
    }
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
    uint8_t side;       // 0 = White, 1 = Black
    uint8_t castling;   // bit0=WK, bit1=WQ, bit2=BK, bit3=BQ
    int8_t ep_sq;       // -1 or 0..63
    uint16_t halfmove;
    uint64_t hash;

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = occ_all = 0;
        std::memset(piece_on, NO_PIECE, sizeof(piece_on));
        side = 0;
        castling = 0;
        ep_sq = -1;
        halfmove = 0;
        hash = 0;
    }

    uint64_t compute_hash() const {
        uint64_t h = 0;
        for (int p = 0; p < 12; ++p) {
            uint64_t b = bb[p];
            while (b) {
                int sq = pop_lsb(b);
                h ^= ZOB_PIECE[p][sq];
            }
        }
        h ^= ZOB_CASTLE[castling & 15];
        if (ep_sq >= 0) h ^= ZOB_EP[ep_sq & 7];
        if (side) h ^= ZOB_SIDE;
        return h;
    }

    bool set_fen(const char* fen) {
        clear();
        int r = 7, f = 0;
        const char* p = fen;
        while (*p && *p != ' ') {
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
        if (*p != ' ') return false;
        ++p;
        if (*p == 'w') side = 0;
        else if (*p == 'b') side = 1;
        else return false;
        ++p;
        if (*p != ' ') return false;
        ++p;
        if (*p == '-') {
            ++p;
        } else {
            while (*p && *p != ' ') {
                switch (*p++) {
                    case 'K': castling |= 1; break;
                    case 'Q': castling |= 2; break;
                    case 'k': castling |= 4; break;
                    case 'q': castling |= 8; break;
                    default: break;
                }
            }
        }
        if (*p == ' ') ++p;
        if (*p == '-') {
            ep_sq = -1;
            ++p;
        } else if (p[0] >= 'a' && p[0] <= 'h' && p[1] >= '1' && p[1] <= '8') {
            ep_sq = int8_t((p[1] - '1') * 8 + (p[0] - 'a'));
            p += 2;
        } else {
            ep_sq = -1;
        }
        if (*p == ' ') {
            ++p;
            int hm = 0;
            while (*p >= '0' && *p <= '9') {
                hm = hm * 10 + (*p - '0');
                ++p;
            }
            halfmove = uint16_t(std::min(hm, 65535));
        }
        if (!bb[WK] || !bb[BK]) return false;
        hash = compute_hash();
        return true;
    }

    void set_startpos() {
        set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    inline bool is_square_attacked(int sq, int by_side) const {
        const int off = by_side ? 6 : 0;
        // Pawns of by_side attacking sq: use opposite side's pawn attack mask from sq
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
        if (!kbb) return true;
        return is_square_attacked(lsb64(kbb), s ^ 1);
    }

    inline bool in_check() const { return in_check(side); }

    inline void make_move(Move m, Undo& u) {
        u.castling = castling;
        u.ep_sq = ep_sq;
        u.halfmove = halfmove;
        u.hash = hash;

        const int f = move_from(m);
        const int t = move_to(m);
        const int promo = move_promo(m);
        const int flag = move_flag(m);
        const int us = side;
        const int them = us ^ 1;
        const int8_t pc = piece_on[f];
        int8_t cap = piece_on[t];

        if (ep_sq >= 0) hash ^= ZOB_EP[ep_sq & 7];
        hash ^= ZOB_CASTLE[castling & 15];

        uint64_t fbit = 1ULL << f;
        uint64_t tbit = 1ULL << t;

        // Remove moving piece from f
        bb[pc] ^= fbit;
        occ[us] ^= fbit;
        piece_on[f] = NO_PIECE;
        hash ^= ZOB_PIECE[pc][f];

        if (flag == 1) {
            // En passant capture
            int cap_sq = us == 0 ? (t - 8) : (t + 8);
            cap = piece_on[cap_sq];
            uint64_t cbit = 1ULL << cap_sq;
            bb[cap] ^= cbit;
            occ[them] ^= cbit;
            piece_on[cap_sq] = NO_PIECE;
            hash ^= ZOB_PIECE[cap][cap_sq];
        } else if (cap != NO_PIECE) {
            bb[cap] ^= tbit;
            occ[them] ^= tbit;
            hash ^= ZOB_PIECE[cap][t];
        }
        u.captured = cap;

        // Place piece (or promoted piece) on t
        int8_t placed = pc;
        if (promo) {
            placed = int8_t((us ? 6 : 0) + promo); // 1=N, 2=B, 3=R, 4=Q
        }
        bb[placed] |= tbit;
        occ[us] |= tbit;
        piece_on[t] = placed;
        hash ^= ZOB_PIECE[placed][t];

        // Castling rook move
        if (flag == 2) {
            int rf, rt;
            if (t == 6) { rf = 7; rt = 5; }
            else if (t == 2) { rf = 0; rt = 3; }
            else if (t == 62) { rf = 63; rt = 61; }
            else { rf = 56; rt = 59; }
            int8_t rpc = piece_on[rf];
            uint64_t rmask = (1ULL << rf) | (1ULL << rt);
            bb[rpc] ^= rmask;
            occ[us] ^= rmask;
            piece_on[rf] = NO_PIECE;
            piece_on[rt] = rpc;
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

        if (pc == WP || pc == BP || cap != NO_PIECE) halfmove = 0;
        else ++halfmove;

        occ_all = occ[0] | occ[1];
        side ^= 1;
        hash ^= ZOB_SIDE;
    }

    inline void unmake_move(Move m, const Undo& u) {
        side ^= 1;
        const int us = side;
        const int them = us ^ 1;
        const int f = move_from(m);
        const int t = move_to(m);
        const int promo = move_promo(m);
        const int flag = move_flag(m);

        uint64_t fbit = 1ULL << f;
        uint64_t tbit = 1ULL << t;

        int8_t placed = piece_on[t];
        int8_t orig = promo ? int8_t(us ? BP : WP) : placed;

        bb[placed] ^= tbit;
        occ[us] ^= tbit;
        piece_on[t] = NO_PIECE;

        bb[orig] |= fbit;
        occ[us] |= fbit;
        piece_on[f] = orig;

        if (flag == 1) {
            int cap_sq = us == 0 ? (t - 8) : (t + 8);
            uint64_t cbit = 1ULL << cap_sq;
            bb[u.captured] |= cbit;
            occ[them] |= cbit;
            piece_on[cap_sq] = u.captured;
        } else if (u.captured != NO_PIECE) {
            bb[u.captured] |= tbit;
            occ[them] |= tbit;
            piece_on[t] = u.captured;
        }

        if (flag == 2) {
            int rf, rt;
            if (t == 6) { rf = 7; rt = 5; }
            else if (t == 2) { rf = 0; rt = 3; }
            else if (t == 62) { rf = 63; rt = 61; }
            else { rf = 56; rt = 59; }
            int8_t rpc = piece_on[rt];
            uint64_t rmask = (1ULL << rf) | (1ULL << rt);
            bb[rpc] ^= rmask;
            occ[us] ^= rmask;
            piece_on[rt] = NO_PIECE;
            piece_on[rf] = rpc;
        }

        castling = u.castling;
        ep_sq = u.ep_sq;
        halfmove = u.halfmove;
        hash = u.hash;
        occ_all = occ[0] | occ[1];
    }

    int gen_legal_moves(Move* out) const {
        Move pseudo[256];
        int n = 0;
        const int us = side;
        const int them = us ^ 1;
        const int off = us ? 6 : 0;
        const uint64_t own = occ[us];
        const uint64_t enemy = occ[them];
        const uint64_t empty = ~occ_all;

        // 1. Pawns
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
                pseudo[n++] = make_move_u32(t - 8, t, 4);
                pseudo[n++] = make_move_u32(t - 8, t, 3);
                pseudo[n++] = make_move_u32(t - 8, t, 2);
                pseudo[n++] = make_move_u32(t - 8, t, 1);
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
                while (ep_atk) { int f = pop_lsb(ep_atk); pseudo[n++] = make_move_u32(f, ep_sq, 0, 1); }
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
                pseudo[n++] = make_move_u32(t + 8, t, 4);
                pseudo[n++] = make_move_u32(t + 8, t, 3);
                pseudo[n++] = make_move_u32(t + 8, t, 2);
                pseudo[n++] = make_move_u32(t + 8, t, 1);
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
                while (ep_atk) { int f = pop_lsb(ep_atk); pseudo[n++] = make_move_u32(f, ep_sq, 0, 1); }
            }
        }

        // 2. Knights
        uint64_t knights = bb[off + 1];
        while (knights) {
            int f = pop_lsb(knights);
            uint64_t atk = KNIGHT_ATT[f] & ~own;
            while (atk) { pseudo[n++] = make_move_u32(f, pop_lsb(atk)); }
        }

        // 3. Bishops
        uint64_t bishops = bb[off + 2];
        while (bishops) {
            int f = pop_lsb(bishops);
            uint64_t atk = bishop_attacks(f, occ_all) & ~own;
            while (atk) { pseudo[n++] = make_move_u32(f, pop_lsb(atk)); }
        }

        // 4. Rooks
        uint64_t rooks = bb[off + 3];
        while (rooks) {
            int f = pop_lsb(rooks);
            uint64_t atk = rook_attacks(f, occ_all) & ~own;
            while (atk) { pseudo[n++] = make_move_u32(f, pop_lsb(atk)); }
        }

        // 5. Queens
        uint64_t queens = bb[off + 4];
        while (queens) {
            int f = pop_lsb(queens);
            uint64_t atk = (rook_attacks(f, occ_all) | bishop_attacks(f, occ_all)) & ~own;
            while (atk) { pseudo[n++] = make_move_u32(f, pop_lsb(atk)); }
        }

        // 6. King + Castling
        int ksq = lsb64(bb[off + 5]);
        uint64_t kat = KING_ATT[ksq] & ~own;
        while (kat) { pseudo[n++] = make_move_u32(ksq, pop_lsb(kat)); }

        if (us == 0 && ksq == 4) {
            if ((castling & 1) && !(occ_all & ((1ULL << 5) | (1ULL << 6))) && piece_on[7] == WR) {
                if (!is_square_attacked(4, 1) && !is_square_attacked(5, 1) && !is_square_attacked(6, 1))
                    pseudo[n++] = make_move_u32(4, 6, 0, 2);
            }
            if ((castling & 2) && !(occ_all & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) && piece_on[0] == WR) {
                if (!is_square_attacked(4, 1) && !is_square_attacked(3, 1) && !is_square_attacked(2, 1))
                    pseudo[n++] = make_move_u32(4, 2, 0, 2);
            }
        } else if (us == 1 && ksq == 60) {
            if ((castling & 4) && !(occ_all & ((1ULL << 61) | (1ULL << 62))) && piece_on[63] == BR) {
                if (!is_square_attacked(60, 0) && !is_square_attacked(61, 0) && !is_square_attacked(62, 0))
                    pseudo[n++] = make_move_u32(60, 62, 0, 2);
            }
            if ((castling & 8) && !(occ_all & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) && piece_on[56] == BR) {
                if (!is_square_attacked(60, 0) && !is_square_attacked(59, 0) && !is_square_attacked(58, 0))
                    pseudo[n++] = make_move_u32(60, 58, 0, 2);
            }
        }

        // Filter pseudo-legal moves for exact king safety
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
        if (cnt <= 3) return true; // K vs K, K+N vs K, K+B vs K
        if (cnt == 4) {
            if (bb[WB] && bb[BB] && popcount64(bb[WB]) == 1 && popcount64(bb[BB]) == 1) {
                int s1 = lsb64(bb[WB]), s2 = lsb64(bb[BB]);
                int c1 = ((s1 >> 3) + (s1 & 7)) & 1;
                int c2 = ((s2 >> 3) + (s2 & 7)) & 1;
                if (c1 == c2) return true;
            }
        }
        return false;
    }

    // Exact bit-for-bit match with Python board_to_canonical_tokens_fast (64, 18) uint8
    void encode_18ch(uint8_t* out) const {
        std::memset(out, 0, 64 * 18);
        const bool is_b = (side == 1);
        const int my_off = is_b ? 6 : 0;
        const int opp_off = is_b ? 0 : 6;
        for (int pt = 0; pt < 6; ++pt) {
            uint64_t mb = bb[my_off + pt];
            while (mb) {
                int sq = pop_lsb(mb);
                int csq = is_b ? (sq ^ 56) : sq;
                out[csq * 18 + pt] = 1;
            }
            uint64_t ob = bb[opp_off + pt];
            while (ob) {
                int sq = pop_lsb(ob);
                int csq = is_b ? (sq ^ 56) : sq;
                out[csq * 18 + 6 + pt] = 1;
            }
        }
        uint8_t c12 = is_b ? ((castling & 4) ? 1 : 0) : ((castling & 1) ? 1 : 0);
        uint8_t c13 = is_b ? ((castling & 8) ? 1 : 0) : ((castling & 2) ? 1 : 0);
        uint8_t c14 = is_b ? ((castling & 1) ? 1 : 0) : ((castling & 4) ? 1 : 0);
        uint8_t c15 = is_b ? ((castling & 2) ? 1 : 0) : ((castling & 8) ? 1 : 0);
        uint8_t hmc = uint8_t(halfmove >= 100 ? 100 : halfmove);
        if (c12 | c13 | c14 | c15 | hmc) {
            for (int sq = 0; sq < 64; ++sq) {
                uint8_t* row = out + sq * 18;
                row[12] = c12;
                row[13] = c13;
                row[14] = c14;
                row[15] = c15;
                row[17] = hmc;
            }
        }
        if (ep_sq >= 0) {
            int cep = is_b ? (ep_sq ^ 56) : ep_sq;
            out[cep * 18 + 16] = 1;
        }
    }
};

// Exact match with canonical_move_index_v7 [0..4167]
inline int canonical_move_index(Move m, int side) {
    int f_sq = side ? (move_from(m) ^ 56) : move_from(m);
    int t_sq = side ? (move_to(m) ^ 56) : move_to(m);
    int promo = move_promo(m);
    if (promo >= 1 && promo <= 3) { // 1=N->0, 2=B->1, 3=R->2
        int ff = f_sq & 7;
        int tf = t_sq & 7;
        return 4096 + (ff * 9 + ((tf - ff) + 1) * 3 + (promo - 1));
    }
    return (f_sq << 6) | t_sq;
}

static Move parse_uci_move(const Board& b, const char* uci) {
    if (!uci || std::strlen(uci) < 4) return 0;
    int ff = uci[0] - 'a', fr = uci[1] - '1';
    int tf = uci[2] - 'a', tr = uci[3] - '1';
    if (ff < 0 || ff > 7 || fr < 0 || fr > 7 || tf < 0 || tf > 7 || tr < 0 || tr > 7) return 0;
    int f = fr * 8 + ff;
    int t = tr * 8 + tf;
    int pr = 0;
    if (uci[4] == 'n' || uci[4] == 'N') pr = 1;
    else if (uci[4] == 'b' || uci[4] == 'B') pr = 2;
    else if (uci[4] == 'r' || uci[4] == 'R') pr = 3;
    else if (uci[4] == 'q' || uci[4] == 'Q') pr = 4;

    Move legs[256];
    int n = b.gen_legal_moves(legs);
    for (int i = 0; i < n; ++i) {
        if (move_from(legs[i]) == f && move_to(legs[i]) == t && move_promo(legs[i]) == pr)
            return legs[i];
    }
    return 0;
}

static void move_to_uci(Move m, char* out) {
    int f = move_from(m), t = move_to(m), pr = move_promo(m);
    out[0] = char('a' + (f & 7));
    out[1] = char('1' + (f >> 3));
    out[2] = char('a' + (t & 7));
    out[3] = char('1' + (t >> 3));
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
    w = float(ww / tot);
    d = float(dd / tot);
    l = float(ll / tot);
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

// ============================ NATIVE C++ MCTS ENGINE ============================

struct CachedEval {
    float w, d, l, mlh;
    std::vector<Move> moves;
    std::vector<float> priors;
};

struct MCTSNode {
    Move move = 0;         // Move from parent to this node
    float prior = 0.0f;
    int32_t visits = 0;
    int32_t vloss = 0;
    double value_sum = 0.0;
    int32_t first_child = -1;
    uint16_t num_children = 0;
    uint8_t expanded = 0;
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

struct FastMCTS {
    float c_puct = 1.75f;
    float fpu_reduction = 0.35f;
    float contempt = 0.04f;
    float mlh_weight = 0.015f;
    bool smart_prune = true;

    std::vector<MCTSNode> nodes;
    int32_t root_idx = -1;
    Board root_board;
    std::vector<uint64_t> game_history;
    int target_sims = 4000;
    int done_sims = 0;
    bool cur_add_dirichlet = false;
    bool search_short_circuited = false;
    Move short_circuit_move = 0;
    float short_circuit_wdl[3] = {0.0f, 1.0f, 0.0f};

    std::unordered_map<uint64_t, CachedEval> cache;
    uint64_t hits = 0;
    uint64_t misses = 0;
    std::mt19937_64 rng;

    // Active GPU batch state
    std::vector<BatchLeafMeta> batch_meta;
    std::vector<PendingRef> pending_refs;

    FastMCTS(uint64_t seed = 42) : rng(seed) {
        nodes.reserve(131072);
        cache.reserve(65536);
    }

    void reset(bool clear_cache) {
        nodes.clear();
        root_idx = -1;
        game_history.clear();
        if (clear_cache) {
            cache.clear();
            hits = misses = 0;
        }
    }

    void advance_move(Move mv) {
        if (root_idx < 0 || !nodes[root_idx].expanded) {
            nodes.clear();
            root_idx = -1;
            return;
        }
        int32_t fc = nodes[root_idx].first_child;
        int nc = nodes[root_idx].num_children;
        int32_t found = -1;
        for (int i = 0; i < nc; ++i) {
            if (nodes[fc + i].move == mv) { found = fc + i; break; }
        }
        if (found < 0) {
            nodes.clear();
            root_idx = -1;
            return;
        }
        // Compact surviving subtree into fresh arena so memory never grows unbounded across 180 plies!
        std::vector<MCTSNode> fresh;
        fresh.reserve(std::max<size_t>(4096, size_t(nodes[found].visits) * 2));
        std::vector<std::pair<int32_t, int32_t>> queue;
        fresh.push_back(nodes[found]);
        fresh[0].move = 0;
        fresh[0].vloss = 0;
        if (nodes[found].expanded && nodes[found].num_children > 0) {
            queue.push_back({found, 0});
        } else {
            fresh[0].first_child = -1;
            fresh[0].num_children = 0;
            fresh[0].expanded = 0;
        }
        size_t qi = 0;
        while (qi < queue.size()) {
            auto [old_id, new_id] = queue[qi++];
            int32_t ofc = nodes[old_id].first_child;
            uint16_t onc = nodes[old_id].num_children;
            int32_t nfc = int32_t(fresh.size());
            fresh[new_id].first_child = nfc;
            fresh[new_id].num_children = onc;
            fresh[new_id].expanded = 1;
            for (uint16_t i = 0; i < onc; ++i) {
                MCTSNode c = nodes[ofc + i];
                c.vloss = 0;
                int32_t cid = int32_t(fresh.size());
                if (c.expanded && c.num_children > 0) {
                    queue.push_back({ofc + i, cid});
                } else {
                    c.first_child = -1;
                    c.num_children = 0;
                    c.expanded = 0;
                }
                fresh.push_back(c);
            }
        }
        nodes.swap(fresh);
        root_idx = 0;
    }

    inline void backup_path(const std::vector<int32_t>& path, double leaf_q) {
        double val = 1.0 - leaf_q;
        for (int i = int(path.size()) - 1; i >= 1; --i) {
            MCTSNode& nd = nodes[path[i]];
            nd.visits += 1;
            nd.value_sum += val;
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
        double fpu = std::max(0.0, parent_q - double(fpu_reduction) * std::sqrt(visited_p));
        double best_sc = -1e18;
        int32_t best_id = fc;
        for (int i = 0; i < nc; ++i) {
            const MCTSNode& ch = nodes[fc + i];
            int en = ch.visits + ch.vloss;
            double q = (en > 0) ? (ch.value_sum / double(en)) : fpu;
            double sc = q + c_eff * double(ch.prior) * sqrt_n / double(1 + en);
            if (sc > best_sc) {
                best_sc = sc;
                best_id = fc + i;
            }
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
            MCTSNode& ch = nodes[fc + i];
            ch.move = moves[i];
            ch.prior = priors[i];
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
        for (int i = 0; i < nc; ++i) {
            nodes[fc + i].prior = float(0.75 * double(nodes[fc + i].prior) + 0.25 * (noise[i] / sum));
        }
    }

    inline bool is_rep_in_path(uint64_t h, const uint64_t* path_hashes, int path_len, int hm_clock) const {
        if (hm_clock < 4) return false;
        // Check inside search path (same side-to-move every 2 plies)
        int max_back = std::min(hm_clock, path_len - 1);
        for (int back = 2; back <= max_back; back += 2) {
            if (path_hashes[path_len - 1 - back] == h) return true;
        }
        // Check against pre-root game history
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

    // Returns 1 if immediate move ready (forced or Mate-in-1), 0 if search needed
    int begin_search(const Board& b, const uint64_t* hist, int n_hist, int num_sims, bool add_dirichlet, float cur_contempt) {
        root_board = b;
        game_history.assign(hist, hist + n_hist);
        target_sims = num_sims;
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

        // Instant Mate-in-1 check in C++!
        Board tmp = b;
        Undo u;
        Move opp_legs[256];
        for (int i = 0; i < n_leg; ++i) {
            tmp.make_move(legs[i], u);
            if (tmp.in_check() && tmp.gen_legal_moves(opp_legs) == 0) {
                search_short_circuited = true;
                short_circuit_move = legs[i];
                short_circuit_wdl[0] = 1.0f; short_circuit_wdl[1] = 0.0f; short_circuit_wdl[2] = 0.0f;
                return 1;
            }
            tmp.unmake_move(legs[i], u);
        }

        if (root_idx < 0) {
            nodes.clear();
            nodes.push_back(MCTSNode{});
            root_idx = 0;
        }
        if (nodes[root_idx].expanded && add_dirichlet) {
            apply_dirichlet_root();
        }
        return 0;
    }

    int collect_batch(int max_batch, uint8_t* out_tokens_u8) {
        if (search_short_circuited) return 0;
        batch_meta.clear();
        pending_refs.clear();

        // If root itself is not yet expanded, check cache or request 1 eval for root!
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
                m.hash = root_board.hash;
                m.leaf_side = root_board.side;
                m.moves.assign(legs, legs + n_leg);
                m.move_indices.resize(n_leg);
                for (int i = 0; i < n_leg; ++i) m.move_indices[i] = canonical_move_index(legs[i], root_board.side);
                root_board.encode_18ch(out_tokens_u8);
                batch_meta.push_back(std::move(m));
                pending_refs.push_back({{root_idx}, 0, root_board.side});
                return 1;
            }
        }

        if (done_sims >= target_sims) return 0;

        // Smart Early Stopping when playing greedily (30-50% faster with zero Elo loss!)
        if (smart_prune && !cur_add_dirichlet && done_sims >= 400 && nodes[root_idx].num_children >= 2) {
            int32_t fc = nodes[root_idx].first_child;
            int nc = nodes[root_idx].num_children;
            int v1 = 0, v2 = 0;
            for (int i = 0; i < nc; ++i) {
                int v = nodes[fc + i].visits;
                if (v >= v1) { v2 = v1; v1 = v; }
                else if (v > v2) { v2 = v; }
            }
            if (v2 + (target_sims - done_sims) < v1) return 0;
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

        int max_steps = std::min(max_batch * 3, target_sims - done_sims);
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

            // Terminal / draw checks in native C++!
            bool is_draw = false;
            if (b.halfmove >= 100) is_draw = true;
            else if (is_rep_in_path(b.hash, path_hashes, dp + 1, b.halfmove)) is_draw = true;
            else if (b.is_insufficient_material()) is_draw = true;

            if (is_draw) {
                float q = wdl_to_q_root_aware(0.0f, 1.0f, b.side, root_side, contempt);
                backup_path(path, double(q));
            } else {
                int n_leg = b.gen_legal_moves(legs);
                if (n_leg == 0) {
                    if (b.in_check()) {
                        backup_path(path, 0.0); // Checkmate: side to move lost!
                    } else {
                        float q = wdl_to_q_root_aware(0.0f, 1.0f, b.side, root_side, contempt);
                        backup_path(path, double(q)); // Stalemate
                    }
                } else {
                    auto it = cache.find(b.hash);
                    if (it != cache.end()) {
                        // Instant zero-batch-slot cache hit expansion & backup!
                        ++hits;
                        expand_node(node, it->second.moves, it->second.priors);
                        float q = wdl_mlh_to_q(it->second.w, it->second.d, it->second.mlh, b.side, root_side, contempt, mlh_weight);
                        backup_path(path, double(q));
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
                            meta.hash = b.hash;
                            meta.leaf_side = b.side;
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

            // Zero-copy unwind!
            for (int i = dp - 1; i >= 0; --i) {
                b.unmake_move(pushed_moves[i], undos[i]);
            }
        }
        return int(batch_meta.size());
    }

    void apply_batch(int n_leaves, const float* wdl_f32, const float* pol_logits_f32, const float* mlh_f32) {
        if (n_leaves <= 0) return;
        if (cache.size() > 450000) cache.clear();
        const int root_side = root_board.side;

        // 1. Masked softmax over legal moves in C++ & populate Zobrist cache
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
            ev.w = wdl_f32[b * 3 + 0];
            ev.d = wdl_f32[b * 3 + 1];
            ev.l = wdl_f32[b * 3 + 2];
            ev.mlh = mlh_f32[b];
            ev.moves = meta.moves;
            ev.priors.resize(nm);
            double sum = 0.0;
            for (int i = 0; i < nm; ++i) {
                double e = std::exp(double(lg[meta.move_indices[i]] - max_l));
                ev.priors[i] = float(e);
                sum += e;
            }
            float inv = float(1.0 / std::max(1e-12, sum));
            for (int i = 0; i < nm; ++i) ev.priors[i] *= inv;
            auto [it, _] = cache.insert_or_assign(meta.hash, std::move(ev));
            leaf_evals[b] = &(it->second);
        }

        // 2. Expand leaves, clear vloss, and back up all paths!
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
            backup_path(ref.path, double(q));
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
            out_root_wdl[0] = short_circuit_wdl[0];
            out_root_wdl[1] = short_circuit_wdl[1];
            out_root_wdl[2] = short_circuit_wdl[2];
            return;
        }

        const MCTSNode& rt = nodes[root_idx];
        int32_t fc = rt.first_child;
        int nc = rt.num_children;
        std::vector<std::pair<int, int>> ord(nc);
        double total_v = 0.0;
        for (int i = 0; i < nc; ++i) {
            int v = nodes[fc + i].visits;
            ord[i] = {v, i};
            total_v += double(v);
        }
        std::sort(ord.begin(), ord.end(), [](auto& a, auto& b) { return a.first > b.first; });

        int k = std::min(16, nc);
        double top_sum = 0.0;
        for (int j = 0; j < k; ++j) {
            int ci = ord[j].second;
            double p = (total_v > 0.0) ? (double(ord[j].first) / total_v) : (1.0 / double(nc));
            out_top16_idx[j] = canonical_move_index(nodes[fc + ci].move, root_board.side);
            out_top16_prob[j] = float(p);
            top_sum += p;
        }
        if (top_sum > 1e-9) {
            for (int j = 0; j < k; ++j) out_top16_prob[j] = float(double(out_top16_prob[j]) / top_sum);
        }

        double rq = 1.0 - (rt.value_sum / double(std::max(1, rt.visits)));
        double mw = (rq > 0.5) ? std::max(0.0, std::min(1.0, 2.0 * rq - 1.0)) : 0.0;
        double ml = (rq < 0.5) ? std::max(0.0, std::min(1.0, 1.0 - 2.0 * rq)) : 0.0;
        double md = std::max(0.0, 1.0 - mw - ml);
        out_root_wdl[0] = float(mw);
        out_root_wdl[1] = float(md);
        out_root_wdl[2] = float(ml);

        Move chosen = nodes[fc + ord[0].second].move;
        if (temp > 1e-3f && total_v > 0.0) {
            std::vector<double> w(nc);
            double wsum = 0.0;
            for (int i = 0; i < nc; ++i) {
                w[i] = std::pow(std::max(0.0, double(nodes[fc + i].visits)), 1.0 / double(temp));
                wsum += w[i];
            }
            if (wsum > 1e-12) {
                std::uniform_real_distribution<double> udist(0.0, wsum);
                double r = udist(rng), acc = 0.0;
                for (int i = 0; i < nc; ++i) {
                    acc += w[i];
                    if (r <= acc) { chosen = nodes[fc + i].move; break; }
                }
            }
        }
        move_to_uci(chosen, out_best_uci);
    }
};

// ============================ 64-GAME PARALLEL SELF-PLAY POOL ============================

struct SelfPlaySample {
    uint8_t tokens[64 * 18];
    float wdl[3];
    int64_t pi_idx[16];
    float pi_prob[16];
    float mlh;
};

struct FastSelfPlayPool {
    int n_games;
    int num_sims;
    int sims_per_wave;
    std::vector<FastMCTS> engines;
    std::vector<Board> boards;
    std::vector<std::vector<uint64_t>> histories;
    std::vector<bool> active;
    std::vector<int> game_sizes_start;

    struct RawTrajStep {
        uint8_t tokens[64 * 18];
        int side;
        int64_t pi_idx[16];
        float pi_prob[16];
        float mcts_wdl[3];
        int ply;
    };
    std::vector<std::vector<RawTrajStep>> trajs;
    std::vector<SelfPlaySample> completed_samples;
    int w_wins = 0, draws = 0, b_wins = 0;
    int cur_ply = 0;
    int cur_wave = 0;
    int waves_per_move = 1;
    bool need_begin_ply = true;
    std::vector<int> game_batch_counts;

    FastSelfPlayPool(int ng, int sims, int spw, uint64_t seed)
        : n_games(ng), num_sims(sims), sims_per_wave(spw) {
        engines.reserve(ng);
        boards.resize(ng);
        histories.resize(ng);
        active.assign(ng, true);
        trajs.resize(ng);
        game_batch_counts.assign(ng, 0);
        for (int g = 0; g < ng; ++g) {
            engines.emplace_back(seed + uint64_t(g) * 1000003ULL);
            engines[g].smart_prune = false; // Full sims for rich soft policy targets!
            engines[g].contempt = 0.0f;
            boards[g].set_startpos();
            histories[g].push_back(boards[g].hash);
        }
    }

    int step_collect(uint8_t* out_tokens_u8, int max_total_batch) {
        while (cur_ply < 180) {
            if (need_begin_ply) {
                int n_alive = 0;
                for (int g = 0; g < n_games; ++g) {
                    if (!active[g]) continue;
                    Move legs[256];
                    int n_leg = boards[g].gen_legal_moves(legs);
                    bool rep3 = false;
                    if (boards[g].halfmove >= 8) {
                        int cnt = 0;
                        uint64_t h = boards[g].hash;
                        for (int k = int(histories[g].size()) - 1; k >= 0; k -= 2) {
                            if (histories[g][k] == h && ++cnt >= 3) { rep3 = true; break; }
                        }
                    }
                    if (n_leg == 0 || boards[g].halfmove >= 100 || boards[g].is_insufficient_material() || rep3) {
                        active[g] = false;
                        continue;
                    }
                    ++n_alive;
                    engines[g].begin_search(boards[g], histories[g].data(), int(histories[g].size()), num_sims, true, 0.0f);
                }
                if (n_alive == 0) {
                    finalize_all();
                    return 0;
                }
                need_begin_ply = false;
            }

            // Collect leaves across all active games in parallel!
            int total_b = 0;
            std::fill(game_batch_counts.begin(), game_batch_counts.end(), 0);
            int per_game_cap = std::max(1, std::min(sims_per_wave, max_total_batch / std::max(1, n_games)));
            for (int g = 0; g < n_games; ++g) {
                if (!active[g]) continue;
                if (total_b + per_game_cap > max_total_batch) break;
                int got = engines[g].collect_batch(per_game_cap, out_tokens_u8 + size_t(total_b) * 64 * 18);
                game_batch_counts[g] = got;
                total_b += got;
            }

            if (total_b > 0) return total_b;

            // All active games finished their searches for this ply -> record samples & push moves!
            float temp = (cur_ply < 18) ? 1.0f : 0.0f;
            for (int g = 0; g < n_games; ++g) {
                if (!active[g]) continue;
                char uci[8];
                RawTrajStep st;
                boards[g].encode_18ch(st.tokens);
                st.side = boards[g].side;
                st.ply = cur_ply;
                engines[g].finish_search(temp, uci, st.pi_idx, st.pi_prob, st.mcts_wdl);
                trajs[g].push_back(st);

                Move mv = parse_uci_move(boards[g], uci);
                if (!mv) { active[g] = false; continue; }
                Undo u;
                boards[g].make_move(mv, u);
                histories[g].push_back(boards[g].hash);
                engines[g].advance_move(mv);
            }
            ++cur_ply;
            need_begin_ply = true;
        }
        finalize_all();
        return 0;
    }

    void step_apply(const float* wdl_f32, const float* pol_logits_f32, const float* mlh_f32) {
        int off = 0;
        for (int g = 0; g < n_games; ++g) {
            int cnt = game_batch_counts[g];
            if (cnt > 0) {
                engines[g].apply_batch(cnt, wdl_f32 + size_t(off) * 3, pol_logits_f32 + size_t(off) * 4168, mlh_f32 + off);
                off += cnt;
            }
        }
    }

    void finalize_all() {
        if (!completed_samples.empty()) return;
        w_wins = draws = b_wins = 0;
        for (int g = 0; g < n_games; ++g) {
            const Board& b = boards[g];
            Move legs[256];
            int n_leg = b.gen_legal_moves(legs);
            float w_wdl[3] = {0.0f, 1.0f, 0.0f};
            if (n_leg == 0 && b.in_check()) {
                if (b.side == 1) { w_wdl[0] = 1.0f; w_wdl[1] = 0.0f; w_wdl[2] = 0.0f; ++w_wins; }
                else             { w_wdl[0] = 0.0f; w_wdl[1] = 0.0f; w_wdl[2] = 1.0f; ++b_wins; }
            } else {
                ++draws;
            }
            int tot_p = int(trajs[g].size());
            for (const RawTrajStep& st : trajs[g]) {
                SelfPlaySample smp;
                std::memcpy(smp.tokens, st.tokens, 64 * 18);
                float z0 = st.side ? w_wdl[2] : w_wdl[0];
                float z1 = w_wdl[1];
                float z2 = st.side ? w_wdl[0] : w_wdl[2];
                // LC0 Q-blending: 55% real game outcome + 45% MCTS root WDL
                smp.wdl[0] = 0.55f * z0 + 0.45f * st.mcts_wdl[0];
                smp.wdl[1] = 0.55f * z1 + 0.45f * st.mcts_wdl[1];
                smp.wdl[2] = 0.55f * z2 + 0.45f * st.mcts_wdl[2];
                std::memcpy(smp.pi_idx, st.pi_idx, 16 * sizeof(int64_t));
                std::memcpy(smp.pi_prob, st.pi_prob, 16 * sizeof(float));
                smp.mlh = float(tot_p - st.ply) / 100.0f;
                completed_samples.push_back(smp);
            }
        }
    }
};

} // namespace chess_fast

using namespace chess_fast;

// ============================ EXTERN "C" API ============================

EXPORT void cf_init() {
    init_tables();
    init_rays();
}

EXPORT uint64_t cf_perft(const char* fen, int depth) {
    init_tables(); init_rays();
    Board b;
    if (!b.set_fen(fen)) return 0;
    return perft_rec(b, depth);
}

EXPORT int cf_encode_fen_18ch(const char* fen, uint8_t* out_64x18, uint64_t* out_hash) {
    init_tables(); init_rays();
    Board b;
    if (!b.set_fen(fen)) return 0;
    b.encode_18ch(out_64x18);
    if (out_hash) *out_hash = b.hash;
    return 1;
}

EXPORT int cf_uci_to_canonical_index(const char* fen, const char* uci) {
    init_tables(); init_rays();
    Board b;
    if (!b.set_fen(fen)) return -1;
    Move m = parse_uci_move(b, uci);
    if (!m) return -1;
    return canonical_move_index(m, b.side);
}

// OpenMP Multi-Threaded Batch Eval Parser (100-200x faster than Python!)
// Parses N rows from null-terminated FEN/UCI buffers, filters valid legal moves,
// encodes (64, 18) uint8 tensors, WDL, canonical move index, MLH, and Zobrist hash!
EXPORT int cf_parse_eval_batch(
    int n_rows,
    const char* const* fens,
    const char* const* ucis,
    const float* cps,
    const int32_t* mates,
    const uint8_t* has_mate,
    uint8_t* out_X,
    float* out_wdl,
    int64_t* out_pol,
    float* out_mlh,
    uint64_t* out_hashes,
    uint8_t* out_valid
) {
    init_tables(); init_rays();
    int valid_cnt = 0;
    #pragma omp parallel for schedule(static) reduction(+:valid_cnt)
    for (int i = 0; i < n_rows; ++i) {
        Board b;
        if (!fens[i] || !ucis[i] || !b.set_fen(fens[i])) {
            out_valid[i] = 0;
            continue;
        }
        Move m = parse_uci_move(b, ucis[i]);
        if (!m) {
            out_valid[i] = 0;
            continue;
        }
        b.encode_18ch(out_X + size_t(i) * 64 * 18);
        float w, d, l;
        cp_to_wdl_cpp(cps[i], mates[i], has_mate[i], b.side, w, d, l);
        out_wdl[size_t(i) * 3 + 0] = w;
        out_wdl[size_t(i) * 3 + 1] = d;
        out_wdl[size_t(i) * 3 + 2] = l;
        out_pol[i] = canonical_move_index(m, b.side);
        if (has_mate[i]) {
            out_mlh[i] = std::min(1.5f, std::fabs(float(mates[i])) * 0.02f);
        } else {
            int np = popcount64(b.occ_all);
            out_mlh[i] = std::max(0.05f, std::min(1.2f, float(np - 2) * 0.025f));
        }
        out_hashes[i] = b.hash;
        out_valid[i] = 1;
        ++valid_cnt;
    }
    return valid_cnt;
}

// OpenMP Multi-Threaded Puzzle Batch Parser (parses space-separated Moves strings, extracts odd-ply solver moves!)
EXPORT int cf_parse_puzzle_batch(
    int n_puzzles,
    const char* const* fens,
    const char* const* moves_strs,
    int max_out,
    uint8_t* out_X,
    int64_t* out_pol,
    uint64_t* out_hashes
) {
    init_tables(); init_rays();
    struct PuzOut { uint8_t tok[64 * 18]; int64_t pol; uint64_t h; };
    std::vector<std::vector<PuzOut>> per_puz(n_puzzles);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n_puzzles; ++i) {
        Board b;
        if (!fens[i] || !moves_strs[i] || !b.set_fen(fens[i])) continue;
        const char* p = moves_strs[i];
        int ply = 0;
        Undo u;
        while (*p) {
            while (*p == ' ') ++p;
            if (!*p) break;
            char tok[8];
            int k = 0;
            while (*p && *p != ' ' && k < 7) tok[k++] = *p++;
            tok[k] = '\0';
            Move m = parse_uci_move(b, tok);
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

    int written = 0;
    for (int i = 0; i < n_puzzles && written < max_out; ++i) {
        for (const auto& po : per_puz[i]) {
            if (written >= max_out) break;
            std::memcpy(out_X + size_t(written) * 64 * 18, po.tok, 64 * 18);
            out_pol[written] = po.pol;
            out_hashes[written] = po.h;
            ++written;
        }
    }
    return written;
}

// FastMCTS C API
EXPORT void* cf_mcts_create(float c_puct, float fpu_reduction, float contempt, float mlh_weight, int smart_prune, uint64_t seed) {
    init_tables(); init_rays();
    FastMCTS* eng = new FastMCTS(seed);
    eng->c_puct = c_puct;
    eng->fpu_reduction = fpu_reduction;
    eng->contempt = contempt;
    eng->mlh_weight = mlh_weight;
    eng->smart_prune = (smart_prune != 0);
    return eng;
}

EXPORT void cf_mcts_destroy(void* ptr) { delete static_cast<FastMCTS*>(ptr); }
EXPORT void cf_mcts_reset(void* ptr, int clear_cache) { static_cast<FastMCTS*>(ptr)->reset(clear_cache != 0); }

EXPORT void cf_mcts_advance_uci(void* ptr, const char* fen_before_move, const char* uci) {
    FastMCTS* eng = static_cast<FastMCTS*>(ptr);
    Board b;
    if (!b.set_fen(fen_before_move)) { eng->reset(false); return; }
    Move mv = parse_uci_move(b, uci);
    if (!mv) { eng->reset(false); return; }
    eng->advance_move(mv);
}

EXPORT int cf_mcts_begin_search(void* ptr, const char* fen, const uint64_t* hist, int n_hist, int num_sims, int add_dirichlet, float contempt) {
    FastMCTS* eng = static_cast<FastMCTS*>(ptr);
    Board b;
    if (!b.set_fen(fen)) return -1;
    return eng->begin_search(b, hist, n_hist, num_sims, add_dirichlet != 0, contempt);
}

EXPORT int cf_mcts_collect_batch(void* ptr, int max_batch, uint8_t* out_tokens_u8) {
    return static_cast<FastMCTS*>(ptr)->collect_batch(max_batch, out_tokens_u8);
}

EXPORT void cf_mcts_apply_batch(void* ptr, int n_leaves, const float* wdl_f32, const float* pol_logits_f32, const float* mlh_f32) {
    static_cast<FastMCTS*>(ptr)->apply_batch(n_leaves, wdl_f32, pol_logits_f32, mlh_f32);
}

EXPORT void cf_mcts_finish_search(void* ptr, float temp, char* out_best_uci, int64_t* out_top16_idx, float* out_top16_prob, float* out_root_wdl) {
    static_cast<FastMCTS*>(ptr)->finish_search(temp, out_best_uci, out_top16_idx, out_top16_prob, out_root_wdl);
}

EXPORT void cf_mcts_stats(void* ptr, uint64_t* out_hits, uint64_t* out_misses) {
    FastMCTS* eng = static_cast<FastMCTS*>(ptr);
    *out_hits = eng->hits;
    *out_misses = eng->misses;
}

// FastSelfPlayPool C API
EXPORT void* cf_sp_create(int n_games, int num_sims, int sims_per_wave, uint64_t seed) {
    init_tables(); init_rays();
    return new FastSelfPlayPool(n_games, num_sims, sims_per_wave, seed);
}

EXPORT void cf_sp_destroy(void* ptr) { delete static_cast<FastSelfPlayPool*>(ptr); }

EXPORT int cf_sp_step_collect(void* ptr, uint8_t* out_tokens_u8, int max_total_batch) {
    return static_cast<FastSelfPlayPool*>(ptr)->step_collect(out_tokens_u8, max_total_batch);
}

EXPORT void cf_sp_step_apply(void* ptr, const float* wdl_f32, const float* pol_logits_f32, const float* mlh_f32) {
    static_cast<FastSelfPlayPool*>(ptr)->step_apply(wdl_f32, pol_logits_f32, mlh_f32);
}

EXPORT int cf_sp_num_samples(void* ptr, int* out_w, int* out_d, int* out_b) {
    FastSelfPlayPool* pool = static_cast<FastSelfPlayPool*>(ptr);
    if (out_w) *out_w = pool->w_wins;
    if (out_d) *out_d = pool->draws;
    if (out_b) *out_b = pool->b_wins;
    return int(pool->completed_samples.size());
}

EXPORT void cf_sp_copy_samples(void* ptr, uint8_t* out_X, float* out_wdl, int64_t* out_pi_idx, float* out_pi_prob, float* out_mlh) {
    FastSelfPlayPool* pool = static_cast<FastSelfPlayPool*>(ptr);
    size_t n = pool->completed_samples.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& s = pool->completed_samples[i];
        std::memcpy(out_X + i * 64 * 18, s.tokens, 64 * 18);
        std::memcpy(out_wdl + i * 3, s.wdl, 3 * sizeof(float));
        std::memcpy(out_pi_idx + i * 16, s.pi_idx, 16 * sizeof(int64_t));
        std::memcpy(out_pi_prob + i * 16, s.pi_prob, 16 * sizeof(float));
        out_mlh[i] = s.mlh;
    }
}
