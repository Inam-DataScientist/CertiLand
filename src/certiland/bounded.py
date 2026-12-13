from __future__ import annotations
import time
import numpy as np
from .product import Product
from .shield import Shield, _fallback_rows, max_safety_probability
class AugmentedProduct:
    def __init__(self, base: Product, m: int):
        if m < 0:
            raise ValueError("m must be >= 0")
        self.base, self.m = base, m
        self.world = base.world
        self.monitor = base.monitor
        C = m + 1
        n, A = base.n_states, base.n_actions
        self.C = C
        self.n_states = n * C
        self.n_actions = A
        c = np.arange(C)
        c_next = np.stack([np.zeros(C, dtype=np.int64), np.minimum(c + 1, m)], axis=1)  
        nxt = base.next[:, None, :, :] * C + c_next[None, :, None, :]
        self.next = np.ascontiguousarray(nxt.reshape(n * C, A, 2))
        prob = np.broadcast_to(base.prob[:, None, :, :], (n, C, A, 2))
        self.prob = np.ascontiguousarray(prob.reshape(n * C, A, 2))
        self.base_state = np.repeat(np.arange(n), C)
        self.counter = np.tile(c, n)
        self.bad = base.bad[self.base_state]
        self.terminal = base.terminal[self.base_state]
        self.landed = base.landed[self.base_state]
        self.world_state = base.world_state[self.base_state]
        self.nq = base.nq
    def initial(self, s):
        v = self.base.initial(s)
        out = np.asarray(v) * self.C
        return int(out) if np.ndim(out) == 0 else out
    def initial_states(self) -> np.ndarray:
        return np.asarray(self.base.initial_states() * self.C, dtype=np.int64)
    def atoms(self) -> dict[str, np.ndarray]:
        return {k: v[self.base_state] for k, v in self.base.atoms().items()}
    def describe(self, u: int) -> str:
        v, c = divmod(int(u), self.C)
        return f"{self.base.describe(v)} | gust-run {c}"
    def game_support(self) -> np.ndarray:
        sup = self.prob > 0
        sup[self.counter == self.m, :, 1] = False
        return sup
def synthesize_bounded(aug: AugmentedProduct) -> Shield:
    t0 = time.perf_counter()
    sup = aug.game_support()
    W = ~aug.bad
    it = 0
    while True:
        it += 1
        ok = np.all(W[aug.next] | ~sup, axis=2)
        W_new = W & ok.any(axis=1)
        if np.array_equal(W_new, W):
            break
        W = W_new
    allowed = np.all(W[aug.next] | ~sup, axis=2) & W[:, None]
    V, Q, _ = max_safety_probability(aug)  
    _fallback_rows(allowed, Q, ~W)
    return Shield(f"bounded_{aug.m}", allowed, W, V, it, time.perf_counter() - t0, {"m": aug.m})
def check_bounded_certificate(aug: AugmentedProduct, shield: Shield) -> bool:
    sup = aug.game_support()
    W = shield.winning
    if np.any(W & aug.bad) or np.any(W & ~shield.allowed.any(axis=1)):
        return False
    esc = shield.allowed[:, :, None] & sup & ~W[aug.next] & W[:, None, None]
    return not esc.any()