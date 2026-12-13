from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from .logic import ctl, pctl
from .logic.ltl import Monitor, parse_ltl
from .product import Product
from .shield import Shield, _fallback_rows, max_safety_probability
from .verification import closed_loop
from .world import World
SAFETY_ONLY = "G(!crash & !collision & !nfz & !geofence & !empty)"
def reach_value_iteration(P: sp.csr_matrix, target: np.ndarray, eps: float = 1e-6,
                          max_iter: int = 100_000) -> tuple[np.ndarray, int]:
    x = target.astype(np.float64)
    for it in range(1, max_iter + 1):
        x_new = np.where(target, 1.0, P @ x)
        if np.max(np.abs(x_new - x)) < eps:
            return x_new, it
        x = x_new
    return x, max_iter
def qualitative_agreement(product: Product, policy: np.ndarray,
                          taus=(0.0, 1e-12, 1e-9, 1e-6), eps: float = 1e-6) -> dict:
    init = product.initial_states()
    P, K, idx, remap = closed_loop(product, policy, init)
    loc = remap[init]
    bad = K.atoms["spec_violated"]
    ag = ctl.check(ctl.parse_ctl("AG !spec_violated"), K)[loc]
    p_graph = pctl.prob_until(P, np.ones(P.shape[0], dtype=bool), bad)[loc]
    p_vi, iters = reach_value_iteration(P, bad, eps)
    p_vi = p_vi[loc]
    pos = p_graph[p_graph > 0]
    out = {
        "starts": int(loc.size),
        "ag_safe": int(ag.sum()),
        "graph_zero_equals_ag": bool(np.array_equal(p_graph == 0.0, ag)),
        "min_positive_violation_prob": float(pos.min()) if pos.size else None,
        "vi_iterations": iters,
        "threshold": {},
    }
    for tau in taus:
        safe_vi = p_vi <= tau
        out["threshold"][str(tau)] = {
            "false_safe": int(np.count_nonzero(safe_vi & ~ag)),  
            "false_unsafe": int(np.count_nonzero(~safe_vi & ag)),
        }
    return out
def ctl_only_ranking(summary: dict) -> dict:
    ag = {m: s["AG_safe_fraction"]["mean"] for m, s in summary.items()}
    ws = {m: s["P_safe_landing_min_start"]["mean"] for m, s in summary.items()}
    return {
        "by_ctl": sorted(ag, key=ag.get, reverse=True),
        "by_pctl_worst_start": sorted(ws, key=ws.get, reverse=True),
        "ag": ag,
        "worst_start": ws,
    }
def safety_only_product(world: World) -> Product:
    return Product(world, Monitor(parse_ltl(SAFETY_ONLY), world.alphabet))
def battery_clock_product(world: World, k: int) -> Product:
    prod = safety_only_product(world)
    b_thr = world.cfg.low_battery - k
    s = prod.world_state
    fly = s < world.n_fly
    batt = np.zeros(prod.n_states, dtype=np.int64)
    batt[fly] = np.unravel_index(s[fly], world.shape)[3] + 1
    clock_bad = fly & (batt <= b_thr)
    prod.bad = prod.bad | clock_bad
    prod.terminal = prod.world_sink | prod.bad
    return prod
def sure_shield_on(prod: Product) -> Shield:
    sup = prod.prob > 0
    W = ~prod.bad
    it = 0
    while True:
        it += 1
        ok = np.all(W[prod.next] | ~sup, axis=2)
        W_new = W & ok.any(axis=1)
        if np.array_equal(W_new, W):
            break
        W = W_new
    allowed = np.all(W[prod.next] | ~sup, axis=2) & W[:, None]
    V, Q, _ = max_safety_probability(prod)
    _fallback_rows(allowed, Q, ~W)
    return Shield("sure", allowed, W, V, it, 0.0)
def lift_policy(src: Product, policy: np.ndarray, dst: Product) -> np.ndarray:
    q_ok = int(np.flatnonzero(~src.monitor.is_bad)[0])
    per_world = policy[np.arange(src.world.n_states) * src.nq + q_ok]
    return per_world[dst.world_state]
def lift_allowed(src: Product, allowed: np.ndarray, dst: Product) -> np.ndarray:
    q_ok = int(np.flatnonzero(~src.monitor.is_bad)[0])
    per_world = allowed[np.arange(src.world.n_states) * src.nq + q_ok]
    return per_world[dst.world_state]
def reachable_states(product: Product) -> np.ndarray:
    sup = product.prob > 0
    reach = np.zeros(product.n_states, dtype=bool)
    frontier = np.unique(product.initial_states())
    reach[frontier] = True
    while frontier.size:
        nxt = product.next[frontier][sup[frontier]]
        nxt = np.unique(nxt[~reach[nxt]])
        reach[nxt] = True
        frontier = nxt
    return reach
def compare_permissiveness(full: Product, ltl_shield: Shield, lifted_allowed: np.ndarray,
                           lifted_winning: np.ndarray) -> dict:
    live = ~full.terminal & ltl_shield.winning & reachable_states(full)
    a_ltl = ltl_shield.allowed[live]
    a_sub = lifted_allowed[live] & lifted_winning[live][:, None]
    return {
        "states_compared": int(live.sum()),
        "subset_of_ltl": bool(np.all(a_sub <= a_ltl)),
        "mean_allowed_ltl": float(a_ltl.sum(1).mean()),
        "mean_allowed_substitute": float(a_sub.sum(1).mean()),
        "fraction_actions_lost": float(1.0 - a_sub.sum() / max(1, a_ltl.sum())),
        "states_losing_all_actions": int(np.count_nonzero(a_sub.sum(1) == 0)),
    }
def random_policy_metrics(product: Product, allowed: np.ndarray) -> dict:
    n, A = product.n_states, product.n_actions
    w = allowed / allowed.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(n), A * 2)
    vals = (w[:, :, None] * product.prob).ravel()
    keep = vals > 0
    P = sp.csr_matrix((vals[keep], (rows[keep], product.next.ravel()[keep])), shape=(n, n))
    P.sum_duplicates()
    init = product.initial_states()
    viol = pctl.prob_until(P, np.ones(n, dtype=bool), product.bad)[init]
    steps = pctl.expected_steps(P, product.terminal)[init]
    return {"P_violation_mean": float(viol.mean()), "P_violation_max": float(viol.max()),
            "expected_steps": float(steps[np.isfinite(steps)].mean())}
def memory_witness(world: World) -> dict | None:
    c = world.cfg
    if c.cost_up != 2 or c.cost_hover != 1:
        return None
    up, hover = 5, 4
    b1 = c.low_battery + 1
    for x, y in world.flying_cells(c.max_alt):
        for z in range(2, c.max_alt + 1):
            try:
                a0 = world.encode(x, y, z - 1, b1)
                b0 = world.encode(x, y, z, b1)
            except ValueError:
                continue
            if world.resolve(x, y, z - 1, b1) != a0 or world.resolve(x, y, z, b1) != b0:
                continue
            target = world.resolve(x, y, z, b1 - 2)
            if target >= world.n_fly:
                continue
            a_end = int(world.next[a0, up, 0])
            b_mid = int(world.next[b0, hover, 0])
            b_end = int(world.next[b_mid, hover, 0])
            if a_end == target == b_end:
                return {"target": world.describe(target),
                        "history_A": [world.describe(a0), "UP", world.describe(a_end)],
                        "history_B": [world.describe(b0), "HOVER", world.describe(b_mid),
                                      "HOVER", world.describe(b_end)],
                        "steps_since_low": {"A": 0, "B": 1}}
    return None
def monitor_dependence(product: Product, shield: Shield) -> dict:
    reach = reachable_states(product) & ~product.terminal
    S = product.world_state
    idx = np.flatnonzero(reach)
    order = np.argsort(S[idx], kind="stable")
    idx = idx[order]
    s_sorted = S[idx]
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    ends = np.r_[starts[1:], idx.size]
    in_w = dep_w = dep_a = 0
    for a, b in zip(starts, ends):
        vs = idx[a:b]
        w = shield.winning[vs]
        if w.any():
            in_w += 1
        if w.any() and not w.all():
            dep_w += 1
        rows = shield.allowed[vs[w]]
        if rows.shape[0] > 1 and np.any(rows != rows[0]):
            dep_a += 1
    both = 0
    for a, b in zip(starts, ends):
        vs = idx[a:b]
        w = shield.winning[vs]
        rows = shield.allowed[vs[w]]
        if (w.any() and not w.all()) or (rows.shape[0] > 1 and np.any(rows != rows[0])):
            both += 1
    return {"world_states_certified_for_some_q": in_w, "winning_depends_on_q": dep_w,
            "allowed_depends_on_q": dep_a, "any_dependence": both}