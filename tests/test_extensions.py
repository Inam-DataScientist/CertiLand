import numpy as np
from _helpers import small_cfg, small_ctx
from certiland.ablation import (
    battery_clock_product,
    compare_permissiveness,
    lift_allowed,
    lift_policy,
    memory_witness,
    qualitative_agreement,
    safety_only_product,
    sure_shield_on,
)
from certiland.bounded import AugmentedProduct, check_bounded_certificate, synthesize_bounded
from certiland.config import Config
from certiland.deep import DQNConfig, network_policy, product_features, train_dqn
from certiland.experiment import build_context
from certiland.logic import ctl, pctl
from certiland.rl import greedy_policy, train_lagrangian
from certiland.shield import synthesize_sure
from certiland.verification import certify, closed_loop
from certiland.world import World
def _sure():
    ctx = small_ctx()
    return ctx, synthesize_sure(ctx.product)
def test_ag_equals_probability_zero_on_closed_loops():
    ctx, sh = _sure()
    rng = np.random.default_rng(3)
    for _ in range(5):
        pol = np.array([rng.choice(np.flatnonzero(r)) for r in sh.allowed])
        r = qualitative_agreement(ctx.product, pol, taus=(0.0,))
        assert r["graph_zero_equals_ag"]
        assert r["threshold"]["0.0"]["false_safe"] == 0
def test_af_equals_almost_sure_on_acyclic_closed_loops():
    ctx, sh = _sure()
    pol = np.argmax(sh.allowed, axis=1)
    init = ctx.product.initial_states()
    P, K, idx, remap = closed_loop(ctx.product, pol, init)
    af = ctl.check(ctl.parse_ctl("AF landed"), K)
    p1 = pctl.prob_until(P, np.ones(P.shape[0], bool), K.atoms["landed"]) >= 1.0 - 1e-12
    assert np.array_equal(af, p1)
def test_battery_clock_shield_is_sound_and_no_more_permissive():
    ctx, sh_ltl = _sure()
    world, full = ctx.world, ctx.product
    k = 4
    pc = battery_clock_product(world, k)
    shc = sure_shield_on(pc)
    win = lift_allowed(pc, shc.winning[:, None], full)[:, 0]
    cmp = compare_permissiveness(full, sh_ltl, lift_allowed(pc, shc.allowed, full), win)
    assert cmp["subset_of_ltl"] 
    pol = lift_policy(pc, np.argmax(shc.allowed, axis=1), full)
    init = full.initial_states()
    P, K, idx, remap = closed_loop(full, pol, init)
    ag = ctl.check(ctl.parse_ctl("AG !spec_violated"), K)[remap[init]]
    start_ok = shc.winning[pc.initial_states()]
    assert np.all(ag[start_ok])
def test_memory_witness_exists_iff_climb_cost_differs():
    assert memory_witness(World(Config.load(None, []).world)) is not None
    unit = Config.load(None, ["world.cost_up=1"])
    assert memory_witness(World(unit.world)) is None
def test_safety_only_monitor_is_memoryless():
    p = safety_only_product(small_ctx().world)
    assert p.nq == 2
def test_bounded_shield_monotone_in_m_and_converges_to_sure():
    ctx, sh = _sure()
    p = ctx.product
    init = p.initial_states()
    prev = 2.0
    for m in (0, 1, 2, p.world.B + 1):
        aug = AugmentedProduct(p, m)
        sb = synthesize_bounded(aug)
        assert check_bounded_certificate(aug, sb)
        frac = sb.winning[aug.initial_states()].mean()
        assert frac <= prev + 1e-12
        prev = frac
    assert np.array_equal(sb.winning[aug.initial_states()], sh.winning[init])
def test_bounded_certificate_rejects_corruption():
    ctx, _ = _sure()
    aug = AugmentedProduct(ctx.product, 1)
    sb = synthesize_bounded(aug)
    allowed = np.ones_like(sb.allowed)
    from certiland.shield import Shield
    bad = Shield("x", allowed, sb.winning, sb.safety_value, 0, 0.0)
    assert not check_bounded_certificate(aug, bad)
def test_lagrangian_baseline_runs_and_multiplier_grows():
    cfg = small_cfg(rl={"episodes": 500})
    ctx = build_context(Config.from_dict({**cfg.to_dict(), "experiment": {"methods": ["lagrangian"], "seeds": [0]}}))
    sh = ctx.shields["lagrangian"]
    res, Q, mu = train_lagrangian(ctx.product, sh, cfg.rl, ctx.world.start_states, np.random.default_rng(0))
    assert mu > 0 and res.violated.any()
    assert greedy_policy(Q, sh).shape == (ctx.product.n_states,)
def test_masked_dqn_has_zero_violations_under_sure_shield():
    ctx, sh = _sure()
    tr, net, F = train_dqn(ctx.product, sh, DQNConfig(episodes=150, warmup=100),
                           ctx.world.start_states, np.random.default_rng(0))
    assert tr.violated[tr.start_in_winning].sum() == 0
    pol = network_policy(net, F, sh)
    assert np.all(sh.allowed[np.arange(len(pol)), pol])
    c = certify(ctx.product, pol, ("AG !spec_violated",), ())
    frac_w = sh.winning[ctx.product.initial_states()].mean()
    assert c["ctl"]["AG !spec_violated"]["fraction_initial_satisfied"] >= frac_w - 1e-12
    assert product_features(ctx.product).shape[0] == ctx.product.n_states
