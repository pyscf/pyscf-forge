/* fci_fast.c -- hot kernel of selected CI (C version, called through ctypes).
 *
 * Two operations with the same contract as the Python prototype:
 *   c_hvv  : assemble H_VV on the selected determinant space V (n x n, column major)
 *   c_sigma: one application of H*psi; returns the components inside V plus the
 *            list of (mask, value) outside V (with diagonal energies)
 *
 * Conventions (identical to qcsel.spin_extend):
 *   hs[p*m+q]                      same-spin one-body
 *   es[((p*m+q)*m+r)*m+s] = <pq|rs>_phys
 *   diag = sum h_pp + 1/2 sum_{p,q in D} (<pq|pq> - <pq|qp>)
 *   single(i->a) = h_ai + sum_{j in D, j != i} (<aj|ij> - <aj|ji>)
 *   double(ij->ab) = <ab|ij> - <ab|ji>
 *
 * Build: clang -O3 -fPIC -shared -o fci_fast.dylib fci_fast.c -lm
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 64

static inline int pc(uint64_t x) { return __builtin_popcountll(x); }

/* ---------- 哈希：mask → V 内下标 ---------- */
typedef struct { uint64_t *keys; int *val; size_t cap, n; } IdxMap;

static size_t np2(size_t x) { size_t p = 1; while (p < x) p <<= 1; return p; }
static inline size_t h64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33; return (size_t)k;
}
static void idx_init(IdxMap *m, size_t cap) {
    m->cap = np2(cap * 2 + 16);
    m->keys = (uint64_t *)malloc(m->cap * sizeof(uint64_t));
    m->val = (int *)malloc(m->cap * sizeof(int));
    for (size_t i = 0; i < m->cap; i++) m->val[i] = -1;
    m->n = 0;
}
static void idx_free(IdxMap *m) { free(m->keys); free(m->val); }
static void idx_put(IdxMap *m, uint64_t k, int v) {
    size_t i = h64(k) & (m->cap - 1);
    while (m->val[i] != -1 && m->keys[i] != k) i = (i + 1) & (m->cap - 1);
    m->keys[i] = k; m->val[i] = v; m->n++;
}
static inline int idx_get(const IdxMap *m, uint64_t k) {
    size_t i = h64(k) & (m->cap - 1);
    while (m->val[i] != -1) { if (m->keys[i] == k) return m->val[i]; i = (i + 1) & (m->cap - 1); }
    return -1;
}

/* ---------- 哈希：mask → 累加值 + 对角能量 ---------- */
typedef struct { uint64_t *keys; double *val; double *diag; uint8_t *used; size_t cap, n; } AccMap;

static void acc_init(AccMap *m, size_t cap) {
    m->cap = np2(cap + 64);
    m->keys = (uint64_t *)malloc(m->cap * sizeof(uint64_t));
    m->val = (double *)calloc(m->cap, sizeof(double));
    m->diag = (double *)calloc(m->cap, sizeof(double));
    m->used = (uint8_t *)calloc(m->cap, 1);
    m->n = 0;
}
static void acc_free(AccMap *m) { free(m->keys); free(m->val); free(m->diag); free(m->used); }
static void acc_grow(AccMap *m) {
    size_t oc = m->cap;
    uint64_t *ok = m->keys; double *ov = m->val, *od = m->diag; uint8_t *ou = m->used;
    m->cap <<= 1;
    m->keys = (uint64_t *)malloc(m->cap * sizeof(uint64_t));
    m->val = (double *)calloc(m->cap, sizeof(double));
    m->diag = (double *)calloc(m->cap, sizeof(double));
    m->used = (uint8_t *)calloc(m->cap, 1);
    m->n = 0;
    for (size_t i = 0; i < oc; i++) {
        if (!ou[i]) continue;
        size_t j = h64(ok[i]) & (m->cap - 1);
        while (m->used[j]) j = (j + 1) & (m->cap - 1);
        m->used[j] = 1; m->keys[j] = ok[i]; m->val[j] = ov[i]; m->diag[j] = od[i]; m->n++;
    }
    free(ok); free(ov); free(od); free(ou);
}
static void build_ee(const double *es, int m, double *ee) {
    for (int p = 0; p < m; p++)
        for (int q = 0; q < m; q++)
            ee[(size_t)p * m + q] = es[(((size_t)p * m + q) * m + p) * m + q]
                                  - es[(((size_t)p * m + q) * m + q) * m + p];
}

static inline double diag_of(uint64_t det, const double *hs, const double *ee, int m) {
    double e = 0.0;
    for (int p = 0; p < m; p++) {
        if (!((det >> p) & 1ULL)) continue;
        e += hs[(size_t)p * m + p];
        for (int q = 0; q < m; q++) {
            if (!((det >> q) & 1ULL)) continue;
            e += 0.5 * ee[(size_t)p * m + q];
        }
    }
    return e;
}

/* ---------- 枚举 H|det> 的连接 ---------- */
/* is_diag=1 时 amp 无意义、由 diag 给出对角能量 */
typedef void (*emit_fn)(void *ctx, uint64_t mask, double amp, double diag, int is_diag);

static void emit_conn(uint64_t det, const double *hs, const double *es,
                      const double *ee, int m, emit_fn cb, void *ctx) {
    int occ[MAXM], vir[MAXM], no = 0, nv = 0;
    for (int p = 0; p < m; p++) { if ((det >> p) & 1ULL) occ[no++] = p; else vir[nv++] = p; }
    double e0 = 0.0;
    for (int a = 0; a < no; a++) {
        int p = occ[a];
        e0 += hs[(size_t)p * m + p];
        for (int b = 0; b < no; b++) {
            int q = occ[b];
            e0 += 0.5 * ee[(size_t)p * m + q];
        }
    }
    cb(ctx, det, 0.0, e0, 1);
    for (int ii = 0; ii < no; ii++) {
        int i = occ[ii];
        for (int aa = 0; aa < nv; aa++) {
            int a = vir[aa];
            if ((a & 1) != (i & 1)) continue;
            double amp = hs[(size_t)a * m + i];
            for (int jj = 0; jj < no; jj++) {
                int j = occ[jj];
                if (j == i) continue;
                amp += es[(((size_t)a * m + j) * m + i) * m + j]
                     - es[(((size_t)a * m + j) * m + j) * m + i];
            }
            if (amp > -1e-14 && amp < 1e-14) continue;
            uint64_t d1 = det ^ (1ULL << i);
            int s = (pc(det & ((1ULL << i) - 1)) + pc(d1 & ((1ULL << a) - 1))) & 1;
            cb(ctx, d1 | (1ULL << a), s ? -amp : amp, 0.0, 0);
        }
    }
    for (int i1 = 0; i1 < no; i1++) {
        for (int i2 = i1 + 1; i2 < no; i2++) {
            int i = occ[i1], j = occ[i2];
            for (int a1 = 0; a1 < nv; a1++) {
                for (int a2 = a1 + 1; a2 < nv; a2++) {
                    int a = vir[a1], b = vir[a2];
                    if (((i & 1) + (j & 1)) != ((a & 1) + (b & 1))) continue;
                    double amp = es[(((size_t)a * m + b) * m + i) * m + j]
                               - es[(((size_t)a * m + b) * m + j) * m + i];
                    if (amp > -1e-14 && amp < 1e-14) continue;
                    uint64_t d = det;
                    int s = 0;
                    s ^= pc(d & ((1ULL << i) - 1)); d ^= 1ULL << i;
                    s ^= pc(d & ((1ULL << j) - 1)); d ^= 1ULL << j;
                    s ^= pc(d & ((1ULL << b) - 1)); d |= 1ULL << b;
                    s ^= pc(d & ((1ULL << a) - 1)); d |= 1ULL << a;
                    cb(ctx, d, (s & 1) ? -amp : amp, 0.0, 0);
                }
            }
        }
    }
}

/* ---------- H_VV ---------- */
typedef struct { const IdxMap *idx; double *H; size_t n, col; } HvvCtx;
static void cb_hvv(void *ctx, uint64_t mask, double amp, double diag, int is_diag) {
    HvvCtx *c = (HvvCtx *)ctx;
    int k = idx_get(c->idx, mask);
    if (k < 0) return;
    c->H[(size_t)k * c->n + c->col] += is_diag ? diag : amp;
}
typedef struct { const IdxMap *idx; double *out; size_t n, ncol, col0; } ColsCtx;
static void cb_cols(void *ctx, uint64_t mask, double amp, double diag, int is_diag) {
    ColsCtx *c = (ColsCtx *)ctx;
    int k = idx_get(c->idx, mask);
    if (k < 0) return;
    c->out[(size_t)k * c->ncol + (c->col0 - 0)] += is_diag ? diag : amp;
}

/* 只算第 col0..col0+ncol-1 列（增量装配用），out 为 n×ncol 行主序 */
int c_hvv_cols(const uint64_t *masks, int n, int col0, int ncol,
               const double *hs, const double *es, int m, double *out) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    ColsCtx c = {&idx, out, (size_t)n, (size_t)ncol, (size_t)col0};
    for (int j = col0; j < col0 + ncol; j++) {
        c.col0 = (size_t)(j - col0);
        emit_conn(masks[j], hs, es, ee, m, cb_cols, &c);
    }
    free(ee);
    idx_free(&idx);
    return 0;
}

int c_hvv(const uint64_t *masks, int n, const double *hs, const double *es, int m, double *H) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    HvvCtx c = {&idx, H, (size_t)n, 0};
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    for (int j = 0; j < n; j++) { c.col = (size_t)j; emit_conn(masks[j], hs, es, ee, m, cb_hvv, &c); }
    free(ee);
    idx_free(&idx);
    return 0;
}

/* ---------- σ = Hψ ---------- */
typedef struct {
    const IdxMap *idx;      /* broadcast 的 V 下标 */
    double *sig;            /* V 内分量，长度 n */
    AccMap *out;            /* V 外累加 */
    const double *c;        /* 系数 */
    double cj;              /* 当前列系数 */
    const double *hs, *ee; int m;
} SigmaCtx;

static void cb_sigma(void *ctx, uint64_t mask, double amp, double diag, int is_diag) {
    SigmaCtx *c = (SigmaCtx *)ctx;
    int k = idx_get(c->idx, mask);
    if (k >= 0) { c->sig[k] += (is_diag ? diag : amp) * c->cj; return; }
    AccMap *m = c->out;
    if ((m->n + 1) * 10 >= m->cap * 6) acc_grow(m);
    size_t i = h64(mask) & (m->cap - 1);
    while (m->used[i] && m->keys[i] != mask) i = (i + 1) & (m->cap - 1);
    if (!m->used[i]) {
        m->used[i] = 1; m->keys[i] = mask; m->val[i] = 0.0;
        m->diag[i] = diag_of(mask, c->hs, c->ee, c->m);
        m->n++;
    }
    m->val[i] += (is_diag ? 0.0 : amp * c->cj);
}

/* 返回 0；out_masks/out_vals/out_diag 由 C malloc，调用 c_free 释放 */
int c_sigma(const uint64_t *masks, const double *coeffs, int n,
            const double *hs, const double *es, int m,
            double *sigma_in, uint64_t **out_masks, double **out_vals, double **out_diag,
            size_t *out_n) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    AccMap out; acc_init(&out, (size_t)n * 16 + 64);
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    SigmaCtx c = {&idx, sigma_in, &out, coeffs, 0.0, hs, ee, m};
    for (int j = 0; j < n; j++) {
        if (coeffs[j] == 0.0) continue;
        c.cj = coeffs[j];
        emit_conn(masks[j], hs, es, ee, m, cb_sigma, &c);
    }
    free(ee);
    *out_n = out.n;
    *out_masks = (uint64_t *)malloc(out.n * sizeof(uint64_t));
    *out_vals = (double *)malloc(out.n * sizeof(double));
    *out_diag = (double *)malloc(out.n * sizeof(double));
    size_t w = 0;
    for (size_t i = 0; i < out.cap; i++) {
        if (!out.used[i]) continue;
        (*out_masks)[w] = out.keys[i];
        (*out_vals)[w] = out.val[i];
        (*out_diag)[w] = out.diag[i];
        w++;
    }
    acc_free(&out);
    idx_free(&idx);
    return 0;
}

void c_free(void *p) { free(p); }

/* ---------- 无哈希：把 H|det> 的连接直接倒进数组（供 numpy 端去重） ---------- */
typedef struct { uint64_t *m; double *v; long n, cap; double cj; int overflow; } DumpCtx;
static void cb_dump(void *ctx, uint64_t mask, double amp, double diag, int is_diag) {
    DumpCtx *c = (DumpCtx *)ctx;
    if (c->n >= c->cap) { c->overflow = 1; return; }
    c->m[c->n] = mask;
    c->v[c->n] = (is_diag ? diag : amp) * c->cj;
    c->n++;
}
long c_conn_dump(const uint64_t *masks, const double *coeffs, int n,
                 const double *hs, const double *es, int m,
                 uint64_t *out_masks, double *out_vals, long cap) {
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    DumpCtx c = {out_masks, out_vals, 0, cap, 0.0, 0};
    for (int j = 0; j < n; j++) {
        if (coeffs[j] == 0.0) continue;
        c.cj = coeffs[j];
        emit_conn(masks[j], hs, es, ee, m, cb_dump, &c);
        if (c.overflow) break;
    }
    free(ee);
    return c.overflow ? -1 : c.n;
}

/* 批量对角能量（用预计算的 ee 表） */
void c_diag_batch(const uint64_t *masks, long count,
                  const double *hs, const double *es, int m, double *out) {
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    for (long i = 0; i < count; i++) out[i] = diag_of(masks[i], hs, ee, m);
    free(ee);
}

/* 多个行列式的连接一次性倒出；lens[j] 给第 j 个源的目标数 */
long c_conn_dump_multi(const uint64_t *masks, int n,
                       const double *hs, const double *es, int m,
                       uint64_t *out_masks, double *out_vals, long cap, long *lens) {
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    DumpCtx c = {out_masks, out_vals, 0, cap, 1.0, 0};
    for (int j = 0; j < n; j++) {
        long start = c.n;
        emit_conn(masks[j], hs, es, ee, m, cb_dump, &c);
        lens[j] = c.n - start;
        if (c.overflow) { free(ee); return -1; }
    }
    free(ee);
    return c.n;
}

/* ================= 引擎：表 + 下标映射 + H/σ（第三轮 C 化） ================= */
typedef struct {
    int m;
    const double *hs, *es, *ee;
    uint64_t *tab; double *diag; long T, capT;
    long *vpos;            /* 表下标 → V 位置（-1 不在 V） */
    long *vidx;            /* V 位置 → 表下标 */
    long *hash; size_t hcap;   /* 表下标 + 1；0 空 */
    uint64_t *vmask; long nV, capV;
    long *fidx; double *famp; long *fown; long flatN, capF;
    long built;
    double *sigma;
} Eng;

static void eng_hash_grow(Eng *e) {
    size_t old = e->hcap; e->hcap = old ? old * 2 : 1024;
    long *h = (long *)calloc(e->hcap, sizeof(long));
    for (size_t i = 0; i < old; i++) {
        long v = e->hash[i];
        if (!v) continue;
        long idx = v - 1;
        size_t j = h64(e->tab[idx]) & (e->hcap - 1);
        while (h[j]) j = (j + 1) & (e->hcap - 1);
        h[j] = v;
    }
    free(e->hash);
    e->hash = h;
}

static void eng_tab_grow(Eng *e) {
    e->capT = e->capT ? e->capT * 2 : 1024;
    e->tab = (uint64_t *)realloc(e->tab, e->capT * sizeof(uint64_t));
    e->diag = (double *)realloc(e->diag, e->capT * sizeof(double));
    e->vpos = (long *)realloc(e->vpos, e->capT * sizeof(long));
    e->sigma = (double *)realloc(e->sigma, e->capT * sizeof(double));
    if (!e->hash) { e->hcap = 1024; e->hash = (long *)calloc(e->hcap, sizeof(long)); }
}

static long eng_tab_find(Eng *e, uint64_t mask) {
    if (!e->T) return -1;
    size_t i = h64(mask) & (e->hcap - 1);
    while (e->hash[i]) {
        long idx = e->hash[i] - 1;
        if (e->tab[idx] == mask) return idx;
        i = (i + 1) & (e->hcap - 1);
    }
    return -1;
}

static long eng_tab_insert(Eng *e, uint64_t mask) {
    long idx = eng_tab_find(e, mask);
    if (idx >= 0) return idx;
    if (e->T >= e->capT) eng_tab_grow(e);
    if ((size_t)(e->T + 1) * 10 >= e->hcap * 6) eng_hash_grow(e);
    idx = e->T++;
    e->tab[idx] = mask;
    e->vpos[idx] = -1;
    e->diag[idx] = diag_of(mask, e->hs, e->ee, e->m);
    size_t j = h64(mask) & (e->hcap - 1);
    while (e->hash[j]) j = (j + 1) & (e->hcap - 1);
    e->hash[j] = idx + 1;
    return idx;
}

typedef struct { Eng *e; long own; } EngCtx;
static void cb_eng(void *ctx, uint64_t mask, double amp, double diag, int is_diag) {
    EngCtx *c = (EngCtx *)ctx;
    Eng *e = c->e;
    long idx = eng_tab_insert(e, mask);
    if (e->flatN >= e->capF) {
        e->capF = e->capF ? e->capF * 2 : 65536;
        e->fidx = (long *)realloc(e->fidx, e->capF * sizeof(long));
        e->famp = (double *)realloc(e->famp, e->capF * sizeof(double));
        e->fown = (long *)realloc(e->fown, e->capF * sizeof(long));
    }
    e->fidx[e->flatN] = idx;
    e->famp[e->flatN] = is_diag ? diag : amp;
    e->fown[e->flatN] = c->own;
    e->flatN++;
}

Eng *eng_new(const double *hs, const double *es, int m) {
    Eng *e = (Eng *)calloc(1, sizeof(Eng));
    e->m = m; e->hs = hs; e->es = es;
    double *ee = (double *)malloc((size_t)m * m * sizeof(double));
    build_ee(es, m, ee);
    e->ee = ee;
    return e;
}
void eng_free(Eng *e) {
    if (!e) return;
    free((void *)e->ee); free(e->tab); free(e->diag); free(e->vpos); free(e->vidx);
    free(e->hash); free(e->vmask); free(e->fidx); free(e->famp); free(e->fown);
    free(e->sigma); free(e);
}
void eng_add_v(Eng *e, uint64_t mask) {
    long idx = eng_tab_insert(e, mask);
    if (e->vpos[idx] >= 0) return;
    if (e->nV >= e->capV) {
        e->capV = e->capV ? e->capV * 2 : 1024;
        e->vmask = (uint64_t *)realloc(e->vmask, e->capV * sizeof(uint64_t));
        e->vidx = (long *)realloc(e->vidx, e->capV * sizeof(long));
    }
    e->vpos[idx] = e->nV;
    e->vmask[e->nV] = mask;
    e->vidx[e->nV] = idx;
    e->nV++;
}
void eng_add_sources(Eng *e) {
    EngCtx c;
    for (long j = e->built; j < e->nV; j++) {
        c.e = e; c.own = j;
        emit_conn(e->vmask[j], e->hs, e->es, e->ee, e->m, cb_eng, &c);
    }
    e->built = e->nV;
}
void eng_build_h(Eng *e, long n, double *H) {
    memset(H, 0, (size_t)n * n * sizeof(double));
    for (long k = 0; k < e->flatN; k++) {
        long tp = e->vpos[e->fidx[k]];
        if (tp < 0) continue;
        H[(size_t)tp * n + e->fown[k]] += e->famp[k];
    }
}
void eng_sigma(Eng *e, const double *coef, long n) {
    memset(e->sigma, 0, (size_t)e->T * sizeof(double));
    (void)n;
    for (long k = 0; k < e->flatN; k++) {
        e->sigma[e->fidx[k]] += e->famp[k] * coef[e->fown[k]];
    }
}
long eng_T(Eng *e) { return e->T; }
long eng_nV(Eng *e) { return e->nV; }
double *eng_sigma_ptr(Eng *e) { return e->sigma; }
double *eng_diag_ptr(Eng *e) { return e->diag; }
long *eng_vidx_ptr(Eng *e) { return e->vidx; }
uint64_t *eng_tab_ptr(Eng *e) { return e->tab; }

/* 从选中空间波函数算自旋轨道 1-RDM：γ_pq = Σ c_D c_D' ⟨D|a†_p a_q|D'⟩ */
void c_rdm_spin(const uint64_t *masks, const double *coeffs, int n, int m, double *gamma) {
    IdxMap idx; idx_init(&idx, (size_t)n);
    for (int i = 0; i < n; i++) idx_put(&idx, masks[i], i);
    memset(gamma, 0, (size_t)m * m * sizeof(double));
    for (int i = 0; i < n; i++) {
        uint64_t det = masks[i];
        double ci = coeffs[i];
        for (int q = 0; q < m; q++) {
            if (!((det >> q) & 1ULL)) continue;
            gamma[(size_t)q * m + q] += ci * ci;
            for (int p = 0; p < m; p++) {
                if ((det >> p) & 1ULL) continue;
                if ((p & 1) != (q & 1)) continue;
                uint64_t d1 = det ^ (1ULL << q);
                int s = (pc(det & ((1ULL << q) - 1)) + pc(d1 & ((1ULL << p) - 1))) & 1;
                uint64_t t = d1 | (1ULL << p);
                int j = idx_get(&idx, t);
                if (j >= 0) gamma[(size_t)p * m + q] += (s ? -1.0 : 1.0) * ci * coeffs[j];
            }
        }
    }
    idx_free(&idx);
}
