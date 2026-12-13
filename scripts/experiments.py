from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
from certiland.ablation import (
    battery_clock_product,
    compare_permissiveness,
    ctl_only_ranking,
    lift_allowed,
    lift_policy,
    memory_witness,
    monitor_dependence,
    qualitative_agreement,
    random_policy_metrics,
    safety_only_product,
    sure_shield_on,
)
from certiland.bounded import AugmentedProduct, check_bounded_certificate, synthesize_bounded
from certiland.config import Config
from certiland.deep import DQNConfig, network_policy, train_dqn
from certiland.experiment import SAFE_LANDING, build_context
from certiland.logic.ltl import Monitor, parse_ltl
from certiland.product import Product
from certiland.rl import greedy_policy, train_q_learning
from certiland.shield import battery_reserve_map, synthesize_prob, synthesize_sure
from certiland.verification import certify
from certiland.world import World
MAIN = Path("results/main")
OUT = Path("results/extended")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "G(!crash & !collision & !nfz & !geofence & !empty)"
SEEDS5 = (0, 1, 2, 3, 4)
METHODS = ("unshielded", "prob_shield", "sure_shield")
def spec_k(k: int) -> str:
    return f"{BASE} & G(low -> F[<={k}] landed)"
def load_policy(method: str, seed: int) -> np.ndarray:
    return np.load(MAIN / method / f"seed_{seed}" / "policy.npy")
def key_metrics(product, policy, cfg) -> dict:
    c = certify(product, policy, cfg.spec.ctl, cfg.spec.pctl)
    return {
        "P_safe": c["pctl"][SAFE_LANDING]["mean"],
        "P_safe_min": c["pctl"][SAFE_LANDING]["min"],
        "P_viol": c["pctl"]["P=? [ F spec_violated ]"]["mean"],
        "P_viol_max": c["pctl"]["P=? [ F spec_violated ]"]["max"],
        "AG": c["ctl"]["AG !spec_violated"]["fraction_initial_satisfied"],
        "steps": c["pctl"]["R=? [ F terminal ]"]["mean_finite"],
    }
def mean_over(rows: list[dict]) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
def dump(name: str, obj) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))
    print("wrote", OUT / f"{name}.json")
def part_logic() -> None:
    cfg = Config.load(MAIN / "config.yaml")
    ctx = build_context(cfg)
    rows = {}
    for m in METHODS:
        rows[m] = []
        for seed in cfg.experiment.seeds:
            t0 = time.perf_counter()
            r = qualitative_agreement(ctx.product, load_policy(m, seed),
                                      taus=(0.0, 1e-12, 1e-9, 1e-6), eps=1e-6)
            r["time_s"] = time.perf_counter() - t0
            rows[m].append(r)
    summary = json.loads((MAIN / "summary.json").read_text())
    agg = {}
    for m, rs in rows.items():
        agg[m] = {
            "graph_zero_equals_ag_all": all(r["graph_zero_equals_ag"] for r in rs),
            "min_positive_violation_prob": min((r["min_positive_violation_prob"] for r in rs
                                                if r["min_positive_violation_prob"]), default=None),
            "false_safe": {t: float(np.mean([r["threshold"][t]["false_safe"] for r in rs]))
                           for t in rs[0]["threshold"]},
            "false_unsafe": {t: float(np.mean([r["threshold"][t]["false_unsafe"] for r in rs]))
                             for t in rs[0]["threshold"]},
            "starts": rs[0]["starts"],
        }
    dump("logic", {"per_seed": rows, "aggregate": agg,
                   "ctl_only_ranking": ctl_only_ranking(summary),
                   "memory_witness": memory_witness(ctx.world),
                   "monitor_dependence": monitor_dependence(ctx.product, synthesize_sure(ctx.product))})
def part_noltl() -> None:
    base_cfg = Config.load(None, [])
    world = World(base_cfg.world)
    out = {"k": {}}
    p_inf = safety_only_product(world)
    sh_inf = sure_shield_on(p_inf)
    pols_inf = []
    for seed in SEEDS5:
        tr = train_q_learning(p_inf, sh_inf, base_cfg.rl, world.start_states, np.random.default_rng(seed))
        pols_inf.append(greedy_policy(tr.Q, sh_inf))
    for k in (8, 6, 4):
        cfg = Config.load(None, [f"spec.safety_ltl={spec_k(k)}"])
        p_k = Product(world, Monitor(parse_ltl(spec_k(k)), world.alphabet))
        init = p_k.initial_states()
        sh_k = synthesize_sure(p_k)
        res = {"monitor_states": p_k.nq}
        ltl_rows = []
        for seed in SEEDS5:
            if k == 8:
                pol = load_policy("sure_shield", seed)
            else:
                tr = train_q_learning(p_k, sh_k, cfg.rl, world.start_states, np.random.default_rng(seed))
                pol = greedy_policy(tr.Q, sh_k)
            ltl_rows.append(key_metrics(p_k, pol, cfg))
        rm = battery_reserve_map(p_k, sh_k, 3)
        res["ltl"] = {"certified_starts": float(sh_k.winning[init].mean()),
                      "mean_reserve": float(np.nanmean(rm)), "learned": mean_over(ltl_rows)}
        rows = [key_metrics(p_k, lift_policy(p_inf, pol, p_k), cfg) for pol in pols_inf]
        res["drop_deadline"] = {
            "learned": mean_over(rows),
            "random": random_policy_metrics(p_k, lift_allowed(p_inf, sh_inf.allowed, p_k)),
            "certified_starts_claimed": float(sh_inf.winning[p_inf.initial_states()].mean()),
        }
        p_c = battery_clock_product(world, k)
        sh_c = sure_shield_on(p_c)
        crows = []
        for seed in SEEDS5:
            tr = train_q_learning(p_c, sh_c, cfg.rl, world.start_states, np.random.default_rng(seed))
            crows.append(key_metrics(p_k, lift_policy(p_c, greedy_policy(tr.Q, sh_c), p_k), cfg))
        win_lift = lift_allowed(p_c, sh_c.winning[:, None], p_k)[:, 0]
        rm_c = battery_reserve_map(p_c, sh_c, 3)
        res["battery_clock"] = {
            "certified_starts": float(sh_c.winning[p_c.initial_states()].mean()),
            "mean_reserve": float(np.nanmean(rm_c)),
            "learned": mean_over(crows),
            "permissiveness": compare_permissiveness(p_k, sh_k, lift_allowed(p_c, sh_c.allowed, p_k), win_lift),
        }
        out["k"][str(k)] = res
        print(k, json.dumps(res, default=float)[:400])
    for cu in (3,):
        cfgc = Config.load(None, [f"world.cost_up={cu}"])
        wc = World(cfgc.world)
        pk = Product(wc, Monitor(parse_ltl(spec_k(6)), wc.alphabet))
        shk = synthesize_sure(pk)
        pc = battery_clock_product(wc, 6)
        shc = sure_shield_on(pc)
        out[f"cost_up_{cu}_k6"] = {
            "ltl_certified": float(shk.winning[pk.initial_states()].mean()),
            "clock_certified": float(shc.winning[pc.initial_states()].mean()),
            "ltl_reserve": float(np.nanmean(battery_reserve_map(pk, shk, 3))),
            "clock_reserve": float(np.nanmean(battery_reserve_map(pc, shc, 3))),
            "permissiveness": compare_permissiveness(
                pk, shk, lift_allowed(pc, shc.allowed, pk), lift_allowed(pc, shc.winning[:, None], pk)[:, 0]),
        }
    dump("noltl", out)
def part_bounded() -> None:
    cfg = Config.load(None, ["experiment.methods=[sure_shield]"])
    ctx = build_context(cfg)
    p = ctx.product
    out = {}
    for m in (1, 2, 3, 5):
        aug = AugmentedProduct(p, m)
        sh = synthesize_bounded(aug)
        init = aug.initial_states()
        rows, tv = [], []
        for seed in SEEDS5:
            tr = train_q_learning(aug, sh, cfg.rl, ctx.world.start_states, np.random.default_rng(seed))
            pol = greedy_policy(tr.Q, sh)
            c = certify(aug, pol, cfg.spec.ctl, cfg.spec.pctl)
            rows.append({
                "P_viol": c["pctl"]["P=? [ F spec_violated ]"]["mean"],
                "P_viol_max": c["pctl"]["P=? [ F spec_violated ]"]["max"],
                "P_safe_min": c["pctl"][SAFE_LANDING]["min"],
                "AG_iid": c["ctl"]["AG !spec_violated"]["fraction_initial_satisfied"],
                "steps": c["pctl"]["R=? [ F terminal ]"]["mean_finite"],
            })
            tv.append(int(tr.violated.sum()))
        out[str(m)] = {"augmented_states": aug.n_states, "iterations": sh.iterations,
                       "synthesis_s": sh.synthesis_time,
                       "certificate": check_bounded_certificate(aug, sh),
                       "certified_starts": float(sh.winning[init].mean()),
                       "train_violations": float(np.mean(tv)), "learned": mean_over(rows)}
        print(m, out[str(m)])
    dump("bounded", out)
def part_mismatch() -> None:
    cfg = Config.load(MAIN / "config.yaml")
    world = World(cfg.world)
    mon = Monitor(parse_ltl(cfg.spec.safety_ltl), world.alphabet)
    perturb = {
        "nominal": [],
        "stronger_gust_p0.4": ["world.wind_prob=0.4"],
        "crosswind_(0,1)": ["world.wind_dir=[0, 1]"],
        "two_cell_gust_(2,0)": ["world.wind_dir=[2, 0]"],
        "no_shelter_z_w=1": ["world.wind_min_alt=1"],
    }
    out = {}
    for name, sets in perturb.items():
        tcfg = Config.load(MAIN / "config.yaml", sets)
        tw = World(tcfg.world)
        if tuple(tw.alphabet) != tuple(world.alphabet):
            raise RuntimeError("alphabet changed")
        tp = Product(tw, mon)
        out[name] = {}
        for m in METHODS:
            rows = [key_metrics(tp, load_policy(m, s), tcfg) for s in cfg.experiment.seeds]
            out[name][m] = mean_over(rows)
        print(name, out[name])
    dump("mismatch", out)
def part_dqn() -> None:
    cfg = Config.load(None, ["experiment.methods=[unshielded, sure_shield]"])
    ctx = build_context(cfg)
    dcfg = DQNConfig(episodes=20_000)
    out = {"config": dcfg.__dict__}
    for m in ("unshielded", "sure_shield"):
        rows = []
        for seed in (0, 1, 2):
            sh = ctx.shields[m]
            tr, net, F = train_dqn(ctx.product, sh, dcfg, ctx.world.start_states, np.random.default_rng(seed))
            pol = network_policy(net, F, sh)
            km = key_metrics(ctx.product, pol, cfg)
            km.update(train_violations=int(tr.violated.sum()),
                      train_success_last10=float(tr.landed[-dcfg.episodes // 10:].mean()),
                      train_time_s=tr.train_time)
            rows.append(km)
            print(m, seed, km)
        out[m] = {"mean": mean_over(rows), "per_seed": rows}
    dump("dqn", out)
def part_lambda() -> None:
    cfg = Config.load(None, ["experiment.methods=[prob_shield]"])
    ctx = build_context(cfg)
    p = ctx.product
    init = p.initial_states()
    out = {}
    for lam in (0.8, 0.9, 0.95, 0.99, 1.0):
        sh = synthesize_prob(p, lam)
        rows, tv = [], []
        for seed in SEEDS5:
            tr = train_q_learning(p, sh, cfg.rl, ctx.world.start_states, np.random.default_rng(seed))
            rows.append(key_metrics(p, greedy_policy(tr.Q, sh), cfg))
            tv.append(int(tr.violated.sum()))
        live = ~p.terminal
        out[str(lam)] = {"train_violations": float(np.mean(tv)), "learned": mean_over(rows),
                         "mean_allowed": float(sh.allowed[live].sum(1).mean()),
                         "almost_sure_starts": float(sh.winning[init].mean())}
        print(lam, out[str(lam)])
    dump("lambda", out)

PARTS = {"logic": part_logic, "noltl": part_noltl, "bounded": part_bounded,
         "mismatch": part_mismatch, "dqn": part_dqn, "lambda": part_lambda}
def part_bound() -> None:
    cfg = Config.load(None, ["experiment.methods=[prob_shield]"])
    ctx = build_context(cfg)
    p = ctx.product
    init = p.initial_states()
    sup = p.prob > 0
    out = {}
    for lam in (0.8, 0.9, 0.95, 0.99, 1.0):
        sh = synthesize_prob(p, lam)
        V = sh.safety_value
        h = np.zeros(p.n_states)
        vmin = (~p.bad).astype(float)
        for _ in range(p.world.B + 2):
            hs = np.where(sup, h[p.next], -np.inf).max(axis=2)
            h = np.where(p.terminal, 0.0, 1.0 + np.where(sh.allowed, hs, -np.inf).max(axis=1))
            q = np.einsum("nak,nak->na", p.prob, vmin[p.next])
            vmin = np.where(p.bad, 0.0, np.where(p.terminal, 1.0, np.where(sh.allowed, q, np.inf).min(axis=1)))
        bound = lam ** h * V
        out[str(lam)] = {"V_star_mean": float(V[init].mean()),
                         "bound_mean": float(bound[init].mean()), "bound_min": float(bound[init].min()),
                         "worst_compliant_mean": float(vmin[init].mean()),
                         "worst_compliant_min": float(vmin[init].min()),
                         "bound_holds": bool(np.all(vmin[init] >= bound[init] - 1e-9)),
                         "mean_horizon": float(h[init].mean())}
        print(lam, out[str(lam)])
    dump("bound", out)

PARTS["bound"] = part_bound
def part_robust() -> None:
    from certiland.shield import synthesize_robust
    cfg = Config.load(MAIN / "config.yaml")
    world = World(cfg.world)
    mon = Monitor(parse_ltl(cfg.spec.safety_ltl), world.alphabet)
    models = {
        "nominal": [],
        "stronger_gust_p0.4": ["world.wind_prob=0.4"],
        "crosswind_(0,1)": ["world.wind_dir=[0, 1]"],
        "two_cell_gust_(2,0)": ["world.wind_dir=[2, 0]"],
        "no_shelter_z_w=1": ["world.wind_min_alt=1"],
    }
    prods = {k: Product(World(Config.load(MAIN / "config.yaml", v).world), mon) for k, v in models.items()}
    families = {
        "nominal+crosswind": ["nominal", "crosswind_(0,1)"],
        "nominal+two_cell": ["nominal", "two_cell_gust_(2,0)"],
        "nominal+crosswind+two_cell": ["nominal", "crosswind_(0,1)", "two_cell_gust_(2,0)"],
    }
    init = prods["nominal"].initial_states()
    out = {}
    for fam, names in families.items():
        sh = synthesize_robust([prods[n] for n in names])
        res = {"certified_starts": float(sh.winning[init].mean()), "synthesis_s": sh.synthesis_time,
               "mean_allowed": float(sh.allowed[~prods["nominal"].terminal & sh.winning].sum(1).mean()),
               "eval": {}}
        pols = []
        for seed in SEEDS5:
            tr = train_q_learning(prods["nominal"], sh, cfg.rl, world.start_states, np.random.default_rng(seed))
            pols.append(greedy_policy(tr.Q, sh))
            res.setdefault("train_violations", []).append(int(tr.violated.sum()))
        for name, tp in prods.items():
            tcfg = Config.load(MAIN / "config.yaml", models[name])
            res["eval"][name] = mean_over([key_metrics(tp, pol, tcfg) for pol in pols])
        out[fam] = res
        print(fam, json.dumps(res, default=float)[:600])
    dump("robust", out)
PARTS["robust"] = part_robust
if __name__ == "__main__":
    for name in sys.argv[1:]:
        t0 = time.perf_counter()
        PARTS[name]()
        print(f"[{name}] done in {time.perf_counter() - t0:.0f}s")
