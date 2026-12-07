"""Fast simulated annealing (numba) over a pool of high-precision candidates.

1) build_pool(): for every orbit and every phase of its grid, compute the exact set of covered samples and keep
   candidates that cover few '0' samples (zeros <= zmax) and enough '1' samples (ones >= omin).
2) sa_run(): replace one spacecraft at a time (targeted: cover a random uncovered '1' sample; neighbour phase of
   the same orbit; or uniform), Metropolis acceptance on the exact error. ~1M moves/s.
"""
import time, json
import numpy as np
import numba as nb
from .solver import Engine


# ------------------------------------------------------------------ pool
@nb.njit(cache=True)
def _stats(A1, A2, has2, tgt, n, OFF):
    M = A1.shape[1]
    ones = np.zeros(M, np.int32); zeros = np.zeros(M, np.int32); h = np.zeros(M, np.uint64)
    stamp = np.zeros(n, np.int32)
    for j in range(M):
        tag = j + 1
        for tr in range(2 if has2 else 1):
            A = A1 if tr == 0 else A2
            for k in range(A.shape[0]):
                st = int(A[k, j]) - OFF
                for s in range(st, st + 10):
                    if s >= 0 and s < n and stamp[s] != tag:
                        stamp[s] = tag
                        if tgt[s]: ones[j] += 1
                        else: zeros[j] += 1
                        x = np.uint64(s + 1) * np.uint64(0x9E3779B97F4A7C15)
                        x ^= x >> np.uint64(29)
                        h[j] ^= x
    return ones, zeros, h


@nb.njit(cache=True)
def _write(A1, A2, has2, j, n, OFF, out, p):
    stamp = np.zeros(n, np.int32)
    for tr in range(2 if has2 else 1):
        A = A1 if tr == 0 else A2
        for k in range(A.shape[0]):
            st = int(A[k, j]) - OFF
            for s in range(st, st + 10):
                if s >= 0 and s < n and stamp[s] == 0:
                    stamp[s] = 1
                    out[p] = s; p += 1
    return p


def build_pool(e: Engine, zmax=8, omin=10, log=print):
    e.build_cache()
    tgt = e.tgt > 0; n = e.n; OFF = e.OFF
    keep = []
    for flat in range(e.p.num_orbits):
        A = e.A[flat]
        A1 = np.ascontiguousarray(A[0]); has2 = len(A) > 1
        A2 = np.ascontiguousarray(A[1]) if has2 else A1
        ones, zeros, h = _stats(A1, A2, has2, tgt, n, OFF)
        ok = np.where((zeros <= zmax) & (ones >= omin))[0]
        if len(ok):
            _, first = np.unique(h[ok], return_index=True)      # drop duplicate masks
            ok = ok[np.sort(first)]
            keep += [(flat, int(j), int(ones[j]), int(zeros[j])) for j in ok]
    keep = np.array(keep)
    cap = int((keep[:, 2] + keep[:, 3]).sum()) + 10
    out = np.empty(cap, np.int32); indptr = np.zeros(len(keep) + 1, np.int64); ptr = 0
    ph = np.empty(len(keep))
    for i, (flat, j, _, _) in enumerate(keep):
        A = e.A[int(flat)]
        A1 = np.ascontiguousarray(A[0]); has2 = len(A) > 1
        A2 = np.ascontiguousarray(A[1]) if has2 else A1
        ptr = _write(A1, A2, has2, int(j), n, OFF, out, ptr)
        indptr[i + 1] = ptr
        ph[i] = e.PH[int(flat)][int(j)]
    log(f"pool: {len(keep)} candidates")
    return dict(flat=keep[:, 0].astype(np.int32), ph=ph, indptr=indptr, idx=out[:ptr])


# ------------------------------------------------------------------ SA
@nb.njit(cache=True)
def sa_run(sel, cnt, orb_use, flat, indptr, idx, tgt, inv_ptr, inv_idx, ones_list,
           orb_start, orb_end, n_main, iters, T0, T1, seed, max_err):
    np.random.seed(seed)
    K = len(sel); n = len(cnt)
    err = 0
    for s in range(n):
        if (cnt[s] > 0) != tgt[s]: err += 1
    best = err; bsel = sel.copy()
    ratio = (T1 / T0) ** (1.0 / max(iters - 1, 1))
    T = T0
    for it in range(iters):
        T *= ratio
        r = np.random.randint(K)
        a = sel[r]
        u = np.random.random()
        if u < 0.5:
            s = ones_list[np.random.randint(len(ones_list))]
            for _ in range(30):
                if cnt[s] == 0: break
                s = ones_list[np.random.randint(len(ones_list))]
            ln = inv_ptr[s + 1] - inv_ptr[s]
            if ln == 0: continue
            b = inv_idx[inv_ptr[s] + np.random.randint(ln)]
        elif u < 0.8 and a < n_main:
            f = flat[a]
            b = a + np.random.randint(-4, 5)
            if b < orb_start[f] or b >= orb_end[f]: continue
        else:
            b = np.random.randint(n_main)
        if b == a: continue
        fa = flat[a]; fb = flat[b]
        if fa != fb and orb_use[fb] >= 5: continue
        d = 0
        for p in range(indptr[a], indptr[a + 1]):
            s = idx[p]; cnt[s] -= 1
            if cnt[s] == 0: d += 1 if tgt[s] else -1
        for p in range(indptr[b], indptr[b + 1]):
            s = idx[p]
            if cnt[s] == 0: d += -1 if tgt[s] else 1
            cnt[s] += 1
        if d <= 0 or np.random.random() < np.exp(-d / T):
            sel[r] = b; orb_use[fa] -= 1; orb_use[fb] += 1; err += d
            if err < best:
                best = err; bsel = sel.copy()
                if best <= max_err: return best, bsel
        else:
            for p in range(indptr[b], indptr[b + 1]): cnt[idx[p]] -= 1
            for p in range(indptr[a], indptr[a + 1]): cnt[idx[p]] += 1
    return best, bsel


def _inverse_index(indptr, idx, tgt, n, ncand):
    owner = np.repeat(np.arange(ncand, dtype=np.int32), np.diff(indptr))
    m = tgt[idx]
    s_arr, c_arr = idx[m], owner[m]
    order = np.argsort(s_arr, kind="stable")
    inv_ptr = np.zeros(n + 1, np.int64); inv_ptr[1:] = np.cumsum(np.bincount(s_arr, minlength=n))
    return inv_ptr, c_arr[order].astype(np.int32)


def anneal(prob, start_fleet, k_target, total_time=270, seed=0, T0=1.5, T1=0.25, iters=3e7,
           zmax=8, omin=10, pool=None, log=print):
    """Shrink/repair `start_fleet` to k_target spacecraft. Returns (fleet, error); feasible iff error <= max_err."""
    e = Engine(prob, m_dro=4, m_lyap=16384, seed=seed)
    e.rebuild([tuple(f) for f in start_fleet])
    while len(e.fleet) > k_target:
        e.drop_best()
    fleet = list(e.fleet)
    if pool is None:
        pool = build_pool(e, zmax, omin, log)
    flat, ph, indptr, idx = pool["flat"], pool["ph"], pool["indptr"], pool["idx"]
    n_main = len(flat)
    # append the start fleet exactly (it may not be inside the pool)
    ex = [np.unique(e.mask_idx(int(f), p)).astype(np.int32) for f, p in fleet]
    indptr = np.concatenate([indptr, indptr[-1] + np.cumsum([len(m) for m in ex])])
    idx = np.concatenate([idx] + ex)
    flat = np.concatenate([flat, np.array([f for f, _ in fleet], np.int32)])
    ph = np.concatenate([ph, np.array([p for _, p in fleet])])
    tgt = e.tgt > 0; n = e.n; max_err = e.max_err
    inv_ptr, inv_idx = _inverse_index(indptr, idx, tgt, n, len(flat))
    ones_list = np.where(tgt)[0].astype(np.int32)
    no = prob.num_orbits
    orb_start = np.zeros(no, np.int64); orb_end = np.zeros(no, np.int64)
    fm = flat[:n_main]
    for f in range(no):
        w = np.where(fm == f)[0]
        if len(w): orb_start[f], orb_end[f] = w[0], w[-1] + 1
    sel = np.arange(n_main, n_main + len(fleet), dtype=np.int64)

    def state(sel):
        cnt = np.zeros(n, np.int32); use = np.zeros(no, np.int32)
        for c in sel:
            cnt[idx[indptr[c]:indptr[c + 1]]] += 1; use[flat[c]] += 1
        return cnt, use

    cnt, use = state(sel)
    log(f"K={len(sel)} start error={int(np.sum((cnt > 0) != tgt))} (max {max_err})")
    t0, rnd, gbest, gfleet = time.time(), 0, 10 ** 9, fleet
    while time.time() - t0 < total_time:
        rnd += 1
        b, bsel = sa_run(sel, cnt, use, flat, indptr, idx, tgt, inv_ptr, inv_idx, ones_list,
                         orb_start, orb_end, n_main, int(iters), T0, T1, seed * 1000 + rnd, max_err)
        log(f"round {rnd}: best error {b}")
        if b < gbest:
            gbest = b; gfleet = [(int(flat[c]), float(ph[c])) for c in bsel]
        if b <= max_err:
            break
        sel = bsel.copy(); cnt, use = state(sel)
    return gfleet, gbest
