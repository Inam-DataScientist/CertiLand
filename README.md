<div align="center">

# 🛬 CertiLand

### Shielded Reinforcement Learning with Certified Safety for UAV Landing

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-%E2%89%A51.24-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy](https://img.shields.io/badge/SciPy-%E2%89%A51.10-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-%E2%89%A53.7-11557C)](https://matplotlib.org/)
[![PyYAML](https://img.shields.io/badge/PyYAML-%E2%89%A56.0-CB171E)](https://pyyaml.org/)
<br>
[![Tests](https://img.shields.io/badge/tests-58%20passed-2EA44F?logo=pytest&logoColor=white)](#-testing)
[![Runtime](https://img.shields.io/badge/runtime-CPU%20only-6E7781)](#-installation)
[![Dataset](https://img.shields.io/badge/dataset-none%20required-6E7781)](#-overview)
[![License](https://img.shields.io/badge/license-MIT-0969DA)](LICENSE)
<br>
![LTL](https://img.shields.io/badge/logic-LTL-8250DF)
![CTL](https://img.shields.io/badge/logic-CTL-8250DF)
![PCTL](https://img.shields.io/badge/logic-PCTL-8250DF)
![Shielding](https://img.shields.io/badge/safe%20RL-shielding-D73A49)
![Model checking](https://img.shields.io/badge/verification-model%20checking-D73A49)

</div>

---

## 📖 Overview

CertiLand keeps model-free reinforcement learning for UAV landing safe **during training** and certifies the learned policy **after training**.

- 🧭 **LTL** specifies collision, no-fly-zone, geofence, battery and landing-deadline requirements and is compiled into a progression monitor.
- 🛡️ A **safety game** against worst-case wind gusts yields a shield that is safe for any learner and maximally permissive.
- 🤖 **Shielded learning** with tabular Q-learning or a masked DQN.
- ✅ **CTL** certifies the deployed policy in the worst case and returns counterexamples.
- 📊 **PCTL** computes exact landing probabilities, expected flight time and the risk of relaxed shields, cross-checked by statistical model checking.

<div align="center">
<img src="docs/framework.png" alt="CertiLand framework" width="95%">
<br>
<sub><b>CertiLand framework.</b> (A) offline shield synthesis, (B) shielded learning, (C) post-hoc certification.</sub>
</div>

---

## 🗂️ Repository Structure

```text
CertiLand/
├── configs/
│   └── default.yaml          # world, specification, learning and evaluation settings
├── docs/
│   └── framework.png         # framework figure
├── scripts/
│   ├── experiments.py        # logic ablation, bounded-gust, mismatch, robust, DQN, lambda
│   ├── case_studies.py       # deadline and scalability studies
│   ├── tables.py             # result tables
│   └── reproduce.sh          # all experiments
├── src/certiland/
│   ├── config.py             # configuration
│   ├── world.py              # UAV landing MDP
│   ├── logic/
│   │   ├── ltl.py            # LTL parser, progression, monitor
│   │   ├── ctl.py            # CTL model checker
│   │   └── pctl.py           # PCTL model checker
│   ├── product.py            # product MDP
│   ├── shield.py             # sure, probabilistic and robust shields, certificate
│   ├── bounded.py            # bounded-gust shield
│   ├── rl.py                 # shielded Q-learning, Lagrangian baseline
│   ├── deep.py               # masked DQN
│   ├── verification.py       # closed-loop certification, SMC, counterexamples
│   ├── ablation.py           # logic ablation
│   ├── experiment.py         # experiment runner
│   ├── plots.py              # figures
│   └── cli.py                # command-line interface
├── tests/                    # unit tests
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## ⚙️ Installation

**Requirements:** Python ≥ 3.10, NumPy ≥ 1.24, SciPy ≥ 1.10, PyYAML ≥ 6.0, Matplotlib ≥ 3.7, pytest ≥ 8.0 (tests only).

```bash
cd CertiLand
python -m venv .venv && source .venv/bin/activate   # optional
pip install -e ".[test]"
```

---

## 🚀 Quick Start

```bash
pytest                                        # run the test suite
python -m certiland spec                      # print the LTL monitor
python -m certiland shield                    # synthesize and certify the shield
python -m certiland run --set experiment.name=main
```

---

## 🧪 Usage

### Run an experiment

```bash
python -m certiland run --config configs/default.yaml --set experiment.name=main
```

### Override configuration values

```bash
python -m certiland run --set world.wind_prob=0.4 --set rl.episodes=50000
```

### Change the temporal-logic specification

```bash
python -m certiland run --set 'spec.safety_ltl=G(!crash & !nfz) & G(low -> F[<=5] landed)'
```

### Summarize and plot a finished run

```bash
python -m certiland summarize results/main
python -m certiland plot results/main
```

### Additional experiments

```bash
python scripts/experiments.py logic noltl bounded mismatch dqn lambda bound robust
python scripts/case_studies.py
python scripts/tables.py results
```

---

## 🔁 Reproducibility

```bash
bash scripts/reproduce.sh
```

Each run writes to `results/<name>/`:

| File | Content |
|---|---|
| `config.yaml` | configuration used for the run |
| `environment.json` | software versions |
| `shields.json` | shield synthesis statistics and certificate |
| `baselines.json` | baseline policies |
| `<method>/seed_<i>/metrics.json` | per-seed metrics |
| `<method>/seed_<i>/train_curve.csv` | training curve |
| `<method>/seed_<i>/policy.npy` | learned policy |

---

## ✅ Testing

```bash
pytest
```

| Component | Checked against |
|---|---|
| LTL progression and monitor | independent LTL semantics |
| CTL operators | brute-force path enumeration |
| PCTL probabilities and expected steps | long-horizon iteration |
| Shield maximality | independent attractor computation |
| Certificate | deliberately broken shields |
| Shielded learning | random play under the shield |

---

## 🛠️ Command Reference

| Task | Command |
|---|---|
| Install | `pip install -e ".[test]"` |
| Run tests | `pytest` |
| Print monitor | `python -m certiland spec` |
| Synthesize shield | `python -m certiland shield` |
| Run experiment | `python -m certiland run` |
| Override configuration | `python -m certiland run --set key=value` |
| Summarize results | `python -m certiland summarize results/<name>` |
| Generate plots | `python -m certiland plot results/<name>` |
| Reproduce all experiments | `bash scripts/reproduce.sh` |

---

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">

**🧭 LTL · 🛡️ Shielding · 🤖 Reinforcement Learning · ✅ CTL · 📊 PCTL**

</div>
