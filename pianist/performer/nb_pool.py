"""Shared GIL-free thread-pool & compile-once chunk dispatcher for Numba kernels.

Replaces per-module ``ThreadPoolExecutor`` / compile-lock / chunk-splitting boilerplate with a single
deadlock-free two-tier pool:
  - ``get_pool()``: leaf pool reserved exclusively for ``@njit(nogil=True)`` chunk workers.
  - ``get_outer_pool()``: outer orchestration pool (e.g. concurrent L/R passes or elbow wrist-ask
    tasks that internally invoke leaf Numba chunks), preventing nested-pool starvation or deadlocks.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import threading

DEFAULT_WORKERS = max(1, min(16, int(os.cpu_count() or 4)))

_POOL_LOCK = threading.Lock()
_LEAF_POOL = None
_OUTER_POOL = None
_COMPILE_LOCKS_GUARD = threading.Lock()
_COMPILE_LOCKS = {}


def get_pool():
    """Return the persistent shared leaf thread pool for GIL-free Numba chunk workers."""
    global _LEAF_POOL
    if _LEAF_POOL is None:
        with _POOL_LOCK:
            if _LEAF_POOL is None:
                _LEAF_POOL = ThreadPoolExecutor(
                    max_workers=DEFAULT_WORKERS, thread_name_prefix='pianist_nb'
                )
    return _LEAF_POOL


def get_outer_pool():
    """Return the persistent outer thread pool for coarse tasks that may invoke leaf chunks."""
    global _OUTER_POOL
    if _OUTER_POOL is None:
        with _POOL_LOCK:
            if _OUTER_POOL is None:
                _OUTER_POOL = ThreadPoolExecutor(
                    max_workers=DEFAULT_WORKERS, thread_name_prefix='pianist_outer'
                )
    return _OUTER_POOL


def _fn_lock(fn):
    key = id(fn)
    lock = _COMPILE_LOCKS.get(key)
    if lock is None:
        with _COMPILE_LOCKS_GUARD:
            lock = _COMPILE_LOCKS.get(key)
            if lock is None:
                lock = threading.Lock()
                _COMPILE_LOCKS[key] = lock
    return lock


_COMPILED_KEYS = set()


def _probe_sig_key(fn, probe_args):
    parts = []
    for a in probe_args:
        if hasattr(a, 'dtype') and hasattr(a, 'ndim'):
            parts.append((type(a).__name__, str(a.dtype), int(a.ndim)))
        elif isinstance(a, tuple) and hasattr(a, '_fields'):
            parts.append((type(a).__name__, tuple(
                (str(x.dtype), int(x.ndim)) if (hasattr(x, 'dtype') and hasattr(x, 'ndim')) else type(x).__name__
                for x in a
            )))
        else:
            parts.append(type(a).__name__)
    return (id(fn), tuple(parts))


def ensure_compiled(fn, *probe_args):
    """Thread-safely compile a Numba dispatcher once per signature before parallel fan-out.

    Returns ``True`` if this call actually executed ``fn(*probe_args)`` to trigger compilation,
    or ``False`` if another thread (or earlier call) had already compiled this signature.
    """
    sigs = getattr(fn, 'signatures', None)
    if sigs is None:
        return False
    sig_key = _probe_sig_key(fn, probe_args)
    if len(sigs) == 0 or sig_key not in _COMPILED_KEYS:
        with _fn_lock(fn):
            if len(fn.signatures) == 0 or sig_key not in _COMPILED_KEYS:
                fn(*probe_args)
                _COMPILED_KEYS.add(sig_key)
                return True
    return False


def dispatch_chunks(fn, total, *args, min_per_chunk=32, max_chunks=None, prewarm_zero=True):
    """Run ``fn(start, end, *args)`` across balanced contiguous chunks of ``[0, total)``.

    For small ``total`` (``<= min_per_chunk``) or single-worker environments, runs inline without
    thread-pool overhead. Thread-safely triggers first-call compilation on a 0-length probe before
    fanning out so concurrent callers never race inside Numba's compiler.
    """
    n = int(total)
    if n <= 0:
        return
    workers = DEFAULT_WORKERS if max_chunks is None else max(1, min(DEFAULT_WORKERS, int(max_chunks)))
    if workers <= 1 or n <= min_per_chunk:
        if prewarm_zero:
            ensure_compiled(fn, 0, 0, *args)
        fn(0, n, *args)
        return
    n_ch = min(workers, max(1, (n + min_per_chunk - 1) // min_per_chunk))
    if n_ch <= 1:
        if prewarm_zero:
            ensure_compiled(fn, 0, 0, *args)
        fn(0, n, *args)
        return
    if prewarm_zero:
        ensure_compiled(fn, 0, 0, *args)
    step = (n + n_ch - 1) // n_ch
    pool = get_pool()
    futs = []
    for c in range(n_ch):
        a = c * step
        if a >= n:
            break
        b = min(n, a + step)
        futs.append(pool.submit(fn, a, b, *args))
    for f in futs:
        f.result()


def dispatch_indexed_chunks(fn, total, *args, min_per_chunk=16, max_chunks=None, prewarm_zero=True):
    """Run ``fn(chunk_id, start, end, *args)`` across balanced chunks of ``[0, total)``.

    Returns the number of chunks ``n_ch`` dispatched (``chunk_id`` runs ``0 .. n_ch - 1``), enabling
    lock-free per-chunk scratch arenas without ``numba.get_thread_id()`` or OpenMP.
    """
    n = int(total)
    if n <= 0:
        return 0
    workers = DEFAULT_WORKERS if max_chunks is None else max(1, min(DEFAULT_WORKERS, int(max_chunks)))
    if workers <= 1 or n <= min_per_chunk:
        if prewarm_zero:
            ensure_compiled(fn, 0, 0, 0, *args)
        fn(0, 0, n, *args)
        return 1
    n_ch = min(workers, max(1, (n + min_per_chunk - 1) // min_per_chunk))
    if n_ch <= 1:
        if prewarm_zero:
            ensure_compiled(fn, 0, 0, 0, *args)
        fn(0, 0, n, *args)
        return 1
    if prewarm_zero:
        ensure_compiled(fn, 0, 0, 0, *args)
    step = (n + n_ch - 1) // n_ch
    pool = get_pool()
    futs = []
    cid = 0
    for c in range(n_ch):
        a = c * step
        if a >= n:
            break
        b = min(n, a + step)
        futs.append(pool.submit(fn, cid, a, b, *args))
        cid += 1
    for f in futs:
        f.result()
    return cid
