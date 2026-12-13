from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats
R = Path("results")
REV = R / "extended"
def ci(vals) -> tuple[float, float]:
    a = np.asarray(vals, float)
    if a.size < 2:
        return float(a.mean()), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, a.size - 1) * a.std(ddof=1) / np.sqrt(a.size))
def pm(m, h, fmt="{:.4f}"):
    return f"${fmt.format(m)}\\pm{fmt.format(h)}$"
def sci(x: float) -> str:
    if x == 0:
        return "$0$"
    e = int(np.floor(np.log10(abs(x))))
    return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"
def sci_pm(m: float, h: float) -> str:
    e = int(np.floor(np.log10(abs(m)))) if m else 0
    return f"$({m / 10 ** e:.1f}\\pm{h / 10 ** e:.1f})\\times10^{{{e}}}$"
def main_table() -> str:
    names = {"unshielded": "Unshielded Q-learning", "reward_shaping": "Reward shaping ($R_{\\mathrm{fail}}{=}100$)",
             "lagrangian": "Lagrangian (CMDP)", "prob_shield": "Probabilistic shield~\\cite{jansen2020safe}",
             "sure_shield": "\\textbf{Sure shield (ours)}"}
    summ = json.loads((R / "main" / "summary.json").read_text())
    summ.update(json.loads((R / "baselines" / "summary.json").read_text()))
    rows = []
    for m in ("unshielded", "reward_shaping", "lagrangian", "prob_shield", "sure_shield"):
        s = summ[m]
        tv = s["train_violations"]
        tv_s = "$\\mathbf{0}$" if tv["mean"] == 0 else f"${tv['mean']:,.0f}\\pm{tv['ci95']:,.0f}$".replace(",", "{,}")
        pv = s["P_spec_violation"]
        pv_s = sci(pv["mean"]) if pv["ci95"] < 1e-12 else sci_pm(pv["mean"], pv["ci95"])
        rows.append(" & ".join([
            names[m], tv_s,
            pm(s["train_success_rate_last10pct"]["mean"], s["train_success_rate_last10pct"]["ci95"], "{:.3f}"),
            pm(s["P_safe_landing"]["mean"], s["P_safe_landing"]["ci95"]),
            pm(s["P_safe_landing_min_start"]["mean"], s["P_safe_landing_min_start"]["ci95"], "{:.3f}"),
            pv_s,
            pm(s["AG_safe_fraction"]["mean"], s["AG_safe_fraction"]["ci95"], "{:.3f}"),
            pm(s["expected_steps"]["mean"], s["expected_steps"]["ci95"], "{:.2f}"),
        ]) + " \\\\")
    d = json.loads((REV / "dqn.json").read_text())
    rows.append("\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Masked DQN, $2\\times10^4$ episodes, three seeds}} \\\\")
    for m, label in (("unshielded", "Unshielded DQN"), ("sure_shield", "\\textbf{Sure-shielded DQN (ours)}")):
        ps = d[m]["per_seed"]
        g = lambda k: ci([r[k] for r in ps])
        tv = g("train_violations")
        tv_s = "$\\mathbf{0}$" if tv[0] == 0 else f"${tv[0]:,.0f}\\pm{tv[1]:,.0f}$".replace(",", "{,}")
        pv = g("P_viol")
        rows.append(" & ".join([
            label, tv_s, pm(*g("train_success_last10"), "{:.3f}"), pm(*g("P_safe")),
            pm(*g("P_safe_min"), "{:.3f}"),
            sci(pv[0]) if pv[1] < 1e-12 else sci_pm(*pv),
            pm(*g("AG"), "{:.3f}"), pm(*g("steps"), "{:.2f}"),
        ]) + " \\\\")
    return "\n".join(rows)
def bounded_table() -> str:
    b = json.loads((REV / "bounded.json").read_text())
    summ = json.loads((R / "main" / "summary.json").read_text())["sure_shield"]
    rows = [f"$\\infty$ (sure) & $84{{,}}546$ & $0.847$ & $0$ & {sci(summ['P_spec_violation']['mean'])} & "
            f"${summ['P_safe_landing_min_start']['mean']:.4f}$ & ${summ['expected_steps']['mean']:.2f}$ \\\\"]
    for m in sorted(b, key=int, reverse=True):
        r = b[m]
        L = r["learned"]
        rows.append(f"${m}$ & ${r['augmented_states']:,}$ & ${r['certified_starts']:.3f}$ & "
                    f"${r['train_violations']:,.0f}$ & {sci(L['P_viol'])} & ${L['P_safe_min']:.4f}$ & "
                    f"${L['steps']:.2f}$ \\\\".replace(",", "{,}"))
    return "\n".join(rows)
def mismatch_table() -> str:
    mm = json.loads((REV / "mismatch.json").read_text())
    rb = json.loads((REV / "robust.json").read_text())["nominal+crosswind+two_cell"]["eval"]
    label = {"nominal": "Nominal", "stronger_gust_p0.4": "$p_w{=}0.4$",
             "crosswind_(0,1)": "Cross-wind $(0,1)$", "two_cell_gust_(2,0)": "Two-cell $(2,0)$",
             "no_shelter_z_w=1": "No shelter $z_w{=}1$"}
    rows = []
    for k in label:
        u, s = mm[k]["unshielded"], mm[k]["sure_shield"]
        r = rb[k]
        cells = [label[k]]
        for x in (u, s, r):
            cells += [f"${x['P_safe']:.3f}$", f"${x['AG']:.3f}$"]
        rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)
if __name__ == "__main__":
    out = Path(sys.argv[1]) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("main", main_table), ("bounded", bounded_table),
                     ("mismatch", mismatch_table)):
        (out / f"{name}.tex").write_text(fn() + "\n")
        print(f"--- {name}\n{fn()}")
