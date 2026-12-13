from __future__ import annotations
import time
from dataclasses import dataclass
import numpy as np
from .product import Product
from .rl import TrainResult
from .shield import Shield
@dataclass(frozen=True)
class DQNConfig:
    episodes: int = 30_000
    hidden: int = 64
    lr: float = 1e-3
    gamma: float = 0.98
    batch: int = 64
    buffer: int = 100_000
    warmup: int = 1_000
    target_sync: int = 1_000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.7
    reward_land: float = 10.0
    penalty_violation: float = 10.0
    step_cost: float = 0.1
    huber: float = 1.0
def product_features(product: Product) -> np.ndarray:
    w = product.world
    n = product.n_states
    s = product.world_state
    fly = s < w.n_fly
    x = np.zeros(n, dtype=np.int64)
    y = np.zeros(n, dtype=np.int64)
    z = np.zeros(n, dtype=np.int64)
    b = np.zeros(n, dtype=np.int64)
    x[fly], y[fly], z[fly], b[fly] = np.unravel_index(s[fly], w.shape)
    F = np.zeros((n, w.W + w.D + w.Z + 1 + product.nq), dtype=np.float32)
    r = np.arange(n)
    F[r[fly], x[fly]] = 1.0
    F[r[fly], w.W + y[fly]] = 1.0
    F[r[fly], w.W + w.D + z[fly]] = 1.0
    F[fly, w.W + w.D + w.Z] = (b[fly] + 1) / w.B
    F[r, w.W + w.D + w.Z + 1 + product.q] = 1.0
    return F
class MLP:
    def __init__(self, d_in: int, hidden: int, d_out: int, rng: np.random.Generator):
        def init(i, o):
            return (rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32)
        self.p = {
            "W1": init(d_in, hidden), "b1": np.zeros(hidden, np.float32),
            "W2": init(hidden, hidden), "b2": np.zeros(hidden, np.float32),
            "W3": init(hidden, d_out) * 0.1, "b3": np.zeros(d_out, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
    def copy_from(self, other: "MLP") -> None:
        for k in self.p:
            self.p[k] = other.p[k].copy()
    def forward(self, X: np.ndarray) -> np.ndarray:
        p = self.p
        h1 = np.maximum(X @ p["W1"] + p["b1"], 0.0)
        h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0.0)
        return h2 @ p["W3"] + p["b3"]
    def train_step(self, X, a, y, lr: float, huber: float) -> float:
        p = self.p
        z1 = X @ p["W1"] + p["b1"]
        h1 = np.maximum(z1, 0.0)
        z2 = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(z2, 0.0)
        out = h2 @ p["W3"] + p["b3"]
        idx = np.arange(X.shape[0])
        err = out[idx, a] - y
        g = np.clip(err, -huber, huber) / X.shape[0]
        dout = np.zeros_like(out)
        dout[idx, a] = g
        grads = {"W3": h2.T @ dout, "b3": dout.sum(0)}
        dh2 = (dout @ p["W3"].T) * (z2 > 0)
        grads["W2"], grads["b2"] = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ p["W2"].T) * (z1 > 0)
        grads["W1"], grads["b1"] = X.T @ dh1, dh1.sum(0)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, gk in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p[k] -= (lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
        return float(np.mean(err ** 2))
def train_dqn(product: Product, shield: Shield, cfg: DQNConfig, start_states: np.ndarray,
              rng: np.random.Generator) -> tuple[TrainResult, MLP, np.ndarray]:
    F = product_features(product)
    A = product.n_actions
    net = MLP(F.shape[1], cfg.hidden, A, rng)
    tgt = MLP(F.shape[1], cfg.hidden, A, rng)
    tgt.copy_from(net)
    allowed = shield.allowed
    nxt, prob = product.next, product.prob
    bad, terminal, landed = product.bad, product.terminal, product.landed
    max_steps = product.world.B + 1
    E = cfg.episodes
    buf_v = np.zeros(cfg.buffer, np.int64)
    buf_a = np.zeros(cfg.buffer, np.int64)
    buf_r = np.zeros(cfg.buffer, np.float32)
    buf_v2 = np.zeros(cfg.buffer, np.int64)
    buf_d = np.zeros(cfg.buffer, bool)
    size = ptr = updates = 0
    returns = np.zeros(E)
    violated = np.zeros(E, bool)
    reached = np.zeros(E, bool)
    steps = np.zeros(E, np.int64)
    start_in_w = np.zeros(E, bool)
    horizon = max(1, int(E * cfg.eps_decay_frac))
    t0 = time.perf_counter()
    for ep in range(E):
        eps = cfg.eps_start + min(1.0, ep / horizon) * (cfg.eps_end - cfg.eps_start)
        v = int(product.initial(int(rng.choice(start_states))))
        start_in_w[ep] = shield.winning[v]
        ret = 0.0
        for t in range(max_steps):
            if terminal[v]:
                break
            mask = allowed[v]
            if rng.random() < eps:
                a = int(rng.choice(np.flatnonzero(mask)))
            else:
                q = net.forward(F[v:v + 1])[0]
                a = int(np.argmax(np.where(mask, q, -np.inf)))
            v2 = int(nxt[v, a, 0] if rng.random() < prob[v, a, 0] else nxt[v, a, 1])
            r = -cfg.step_cost
            if bad[v2]:
                r -= cfg.penalty_violation
                violated[ep] = True
            elif landed[v2]:
                r += cfg.reward_land
                reached[ep] = True
            buf_v[ptr], buf_a[ptr], buf_r[ptr], buf_v2[ptr], buf_d[ptr] = v, a, r, v2, terminal[v2]
            ptr = (ptr + 1) % cfg.buffer
            size = min(size + 1, cfg.buffer)
            if size >= cfg.warmup:
                j = rng.integers(0, size, cfg.batch)
                q2 = tgt.forward(F[buf_v2[j]])
                q2 = np.where(allowed[buf_v2[j]], q2, -np.inf).max(axis=1)
                y = buf_r[j] + np.where(buf_d[j], 0.0, cfg.gamma * q2)
                net.train_step(F[buf_v[j]], buf_a[j], y.astype(np.float32), cfg.lr, cfg.huber)
                updates += 1
                if updates % cfg.target_sync == 0:
                    tgt.copy_from(net)
            ret += r
            steps[ep] = t + 1
            v = v2
        returns[ep] = ret
    res = TrainResult(np.zeros((1, A)), returns, violated, reached, steps, start_in_w,
                      time.perf_counter() - t0)
    return res, net, F
def network_policy(net: MLP, F: np.ndarray, shield: Shield, chunk: int = 65_536) -> np.ndarray:
    out = np.empty(F.shape[0], np.int64)
    for i in range(0, F.shape[0], chunk):
        q = net.forward(F[i:i + chunk])
        out[i:i + chunk] = np.argmax(np.where(shield.allowed[i:i + chunk], q, -np.inf), axis=1)
    return out
