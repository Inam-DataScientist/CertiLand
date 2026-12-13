from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
from .product import Product
@dataclass(frozen=True, eq=False)
class Shield:
    kind: str
    allowed: np.ndarray  
    winning: np.ndarray  
    safety_value: np.ndarray 
    iterations: int
    synthesis_time: float
    info: dict = field(default_factory=dict)
def _support(product: Product) -> np.ndarray:
    return product.prob > 0.0
def max_safety_probability(product: Product, tol: float = 1e-12, max_iter: int = 1_000_000):
    V = (~product.bad).astype(np.float64)
    for it in range(1, max_iter + 1):
        Q = np.einsum("nak,nak->na", product.prob, V[product.next])
        V_new = np.where(product.bad, 0.0, Q.max(axis=1))
        if np.max(np.abs(V_new - V)) <= tol:
            V = V_new
            break
        V = V_new
    else:  
        raise RuntimeError("safety value iteration did not converge")
    Q = np.einsum("nak,nak->na", product.prob, V[product.next])
    return V, Q, it
def _fallback_rows(allowed: np.ndarray, Q: np.ndarray, rows: np.ndarray) -> None:
    if rows.any():
        best = Q[rows] >= Q[rows].max(axis=1, keepdims=True) - 1e-12
        allowed[rows] = best
def no_shield(product: Product) -> Shield:
    n = product.n_states
    return Shield(
        kind="none",
        allowed=np.ones((n, product.n_actions), dtype=bool),
        winning=np.ones(n, dtype=bool),
        safety_value=np.ones(n),
        iterations=0,
        synthesis_time=0.0,
    )
def synthesize_sure(product: Product, tol: float = 1e-12) -> Shield:
    t0 = time.perf_counter()
    sup = _support(product)
    W = ~product.bad
    it = 0
    while True:
        it += 1
        ok = np.all(W[product.next] | ~sup, axis=2)  
        W_new = W & ok.any(axis=1)
        if np.array_equal(W_new, W):
            break
        W = W_new
    allowed = np.all(W[product.next] | ~sup, axis=2) & W[:, None]
    V, Q, _ = max_safety_probability(product, tol)
    _fallback_rows(allowed, Q, ~W)
    return Shield("sure", allowed, W, V, it, time.perf_counter() - t0)
def synthesize_prob(product: Product, lam: float, tol: float = 1e-12) -> Shield:
    if not 0.0 < lam <= 1.0:
        raise ValueError("lambda must be in (0, 1]")
    t0 = time.perf_counter()
    V, Q, it = max_safety_probability(product, tol)
    allowed = Q >= lam * Q.max(axis=1, keepdims=True) - 1e-12
    winning = V >= 1.0 - 1e-9
    return Shield("prob", allowed, winning, V, it, time.perf_counter() - t0, {"lambda": lam})
def build_shield(product: Product, method: str, lam: float = 0.95, tol: float = 1e-12) -> Shield:
    if method in ("unshielded", "reward_shaping", "lagrangian"):
        return no_shield(product)
    if method == "sure_shield":
        return synthesize_sure(product, tol)
    if method == "prob_shield":
        return synthesize_prob(product, lam, tol)
    raise ValueError(f"unknown method {method!r}")
@dataclass(frozen=True)
class Certificate:
    ok: bool
    winning_size: int
    bad_in_winning: int
    empty_rows: int
    escaping_pairs: int
    example: str = ""
def check_certificate(product: Product, shield: Shield) -> Certificate:
    W = shield.winning
    sup = _support(product)
    bad_in_w = int(np.count_nonzero(W & product.bad))
    empty = int(np.count_nonzero(W & ~shield.allowed.any(axis=1)))
    escapes = shield.allowed[:, :, None] & sup & ~W[product.next] & W[:, None, None]
    n_esc = int(np.count_nonzero(escapes))
    example = ""
    if n_esc:
        v, a, k = (int(i) for i in np.argwhere(escapes)[0])
        example = (
            f"state {product.describe(v)} action {a} -> {product.describe(int(product.next[v, a, k]))}"
        )
    return Certificate(
        ok=bad_in_w == 0 and empty == 0 and n_esc == 0,
        winning_size=int(W.sum()),
        bad_in_winning=bad_in_w,
        empty_rows=empty,
        escaping_pairs=n_esc,
        example=example,
    )
def battery_reserve_map(product: Product, shield: Shield, z: int) -> np.ndarray:
    world = product.world
    out = np.full((world.W, world.D), np.nan)
    for x, y in world.flying_cells(z):
        for b in range(1, world.B + 1):
            if shield.winning[product.initial(world.encode(x, y, z, b))]:
                out[x, y] = b
                break
    return out
def synthesize_robust(products: list[Product], tol: float = 1e-12) -> Shield:
    t0 = time.perf_counter()
    base = products[0]
    for p in products[1:]:
        if p.n_states != base.n_states or not np.array_equal(p.bad, base.bad):
            raise ValueError("products must share the state space and the bad set")
    W = ~base.bad
    it = 0
    while True:
        it += 1
        ok = np.ones((base.n_states, base.n_actions), dtype=bool)
        for p in products:
            ok &= np.all(W[p.next] | ~_support(p), axis=2)
        W_new = W & ok.any(axis=1)
        if np.array_equal(W_new, W):
            break
        W = W_new
    allowed = W[:, None].copy()
    for p in products:
        allowed = allowed & np.all(W[p.next] | ~_support(p), axis=2)
    V, Q, _ = max_safety_probability(base, tol)
    _fallback_rows(allowed, Q, ~W)
    return Shield("robust", allowed, W, V, it, time.perf_counter() - t0, {"models": len(products)})
