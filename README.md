# hitl-cobot-agency-sim

**Human-in-the-Loop (HITL) Collaborative Manufacturing Simulator & Statistical Evaluation Toolkit**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An open-source discrete-event simulation (`SimPy`), experimental crossover evaluation suite (`SciPy`, `statsmodels`), and interactive stakeholder decision dashboard (`Streamlit`, `Plotly`) quantifying **measurable trade-offs between worker agency, cognitive/physical workload, weld quality, and net throughput** in a collaborative robotics cell.

> **Research Motivation (NWA AUGMENT / Sociotechnical Robotics):** Industrial AI and cobots can either *subordinate* operators under rigid algorithmic takt schedules or *augment* skilled craftworkers who actively configure, supervise, and adapt automation boundaries. This toolkit models **when, how, and at what operational trade-off workers shape AI/robotic assistance** before running costly shop-floor trials.

---

## 1. Collaborative Welding & Assembly Cell Model

Inspired by an automotive tubular bracket & chassis MIG/MAG welding station (e.g., **ABB IRB 1200** + rotary fixture table), each workpiece passes through four sequential station operations inside a synchronized single-fixture cell:

```mermaid
flowchart LR
    A["1. Fixture Load & Clamp<br/>(Operator Manual)"] --> B["2. Tack Weld<br/>(Delegable: AI / Shared / Worker Rule)"]
    B --> C["3. MIG/MAG Seam Weld<br/>(Delegable: AI / Shared / Worker Rule)"]
    C --> D["4. Inline QC Inspection<br/>(Operator Visual Check)"]
    D -->|Defect Caught| R["In-Station Grind & Rework<br/>(Timed Recovery)"]
    R --> E["Completed Part"]
    D -->|Clean / Uncaught| E
```

### Three Regimes of Worker Agency

| Regime | Worker Agency | Task Allocation & Pacing Mechanism | Primary Operational Trade-Off |
| :--- | :---: | :--- | :--- |
| **`algorithm_led`** | **Low** (~0.11) | AI scheduler assigns cobot/manual welds and enforces compressed takt pacing (`0.86×`); operator has no override or self-pacing authority. | Highest raw cycle speed, **highest NASA-TLX strain (66.8)**, steep late-shift fatigue, and **highest escaped defect rate (8.75%)**. |
| **`advisory_shared`** | **Medium** (~0.54) | AI proposes weld trajectories with calibrated confidence scores & seam-gap explanations; operator approves or overrides (`override_lat`) and monitors the live weld pool. | **Lowest escaped defect rate (3.40%)** via complementary human–AI verification, at the cost of per-cycle review latency and vigilance load. |
| **`worker_configured`** | **High** (~0.89) | Operator sets confidence threshold $\theta$ to auto-delegate repetitive tack/seam welds, adapts $\theta$ mid-shift after observed defects, focuses manual skill on complex joints, and regulates micro-breaks. | **Lowest NASA-TLX workload (42.9)**, **highest autonomy**, cuts escaped defects by **53%** vs. algorithmic pacing while retaining **95% of peak net good-part throughput**. |

---

## 2. Human-Factors & Process Formulations

- **Exponential Fatigue & Recovery (Konz / Jaber–Givi):**
  $$F(t + \Delta t) = 1 - (1 - F(t)) \exp(-\lambda_{\text{fatigue}} \cdot I_{\text{load}} \cdot \Delta t), \qquad F_{\text{rest}}(t + \Delta t) = F(t) \exp(-\mu_{\text{rec}} \cdot \eta \cdot \Delta t)$$
  Elevated fatigue slows manual handling ($+32\%$ at $F=1$), increases manual weld defect probability, and degrades visual QC defect-detection sensitivity.
- **Asymmetric Dynamic Trust Calibration (Lee & See, 2004):**
  Successful cobot executions increment trust asymptotically toward $\tau_{\max}$, whereas observed cobot defects trigger a negativity-biased drop ($\Delta \tau^- > \Delta \tau^+$) moderated by AI seam-explanation clarity.
- **Decomposed Workload & Agency:**
  - **NASA-TLX (Hart, 2006):** Computes all six subscales (*Mental, Physical, Temporal, Performance, Effort, Frustration*) from physical/cognitive duty ratios, rework load, and fatigue.
  - **Behavioral Agency Index:** Combines *decision authority*, *self-pacing autonomy*, and *AI threshold configuration control* (Morgeson & Humphrey, 2006).

---

## 3. Reference Study Results ($N = 30$ Balanced Williams Crossover)

Each simulated study assigns $N = 30$ heterogeneous operators across all 6 sequences of a **$3 \times 3$ Williams Latin Square crossover** (2 eight-hour shifts per regime = 180 shifts), balancing period learning and first-order carryover effects.

![Primary Crossover KPIs](results/regime_kpis.png)

### Intra-Shift Fatigue, Trust & Defect Escape Over 8 Hours
Short 1-hour lab sprints mask fatigue accumulation; over a full 8-hour shift, rigid algorithmic pacing degrades operator inspection vigilance and drives cumulative defect escape:

![Intra-Shift Dynamics](results/shift_dynamics.png)

### Multi-Objective Pareto Frontier & Threshold Tuning ($\theta \in [0.45, 0.93]$)
Sweeping the worker's confidence threshold $\theta$ maps the continuous Pareto frontier between shared-control quality assurance and high-throughput cobot delegation:

![Pareto Frontier](results/pareto_frontier.png)

### Decomposed NASA-TLX Subscales & Crossover Power Analysis

| NASA-TLX Subscales | Crossover RM-ANOVA Power |
| :---: | :---: |
| ![NASA-TLX](results/nasa_tlx_subscales.png) | ![Power Analysis](results/power_analysis.png) |

---

## 4. Repository Structure

```text
hitl-cobot-agency-sim/
├── src/hitlsim/
│   ├── config.py          # Cell subtask specs (ABB IRB 1200 inspired) & shift parameters
│   ├── dynamics.py        # Exponential fatigue/recovery, Lee-See trust, NASA-TLX & agency math
│   ├── model.py           # SimPy single-fixture discrete-event cell simulation & shift traces
│   ├── experiment.py      # 3x3 Williams crossover study, threshold sweep & mixed-methods generator
│   ├── analysis.py        # AnovaRM + Greenhouse-Geisser, Holm paired post-hocs, LMM (ICC/R²), TOPSIS
│   ├── plotting.py        # Publication-grade Matplotlib figure suite
│   └── app.py             # 5-tab interactive Streamlit stakeholder explorer
├── notebooks/
│   └── study_protocol.ipynb  # Executed lab/field study protocol & mixed-methods triangulation
├── scripts/
│   ├── generate_artifacts.py # Reproducibly builds CSV datasets in data/ & PNG plots in results/
│   └── build_notebook.py     # Generates structured protocol notebook source
├── data/                     # Reference 30-operator crossover dataset, traces & Pareto sweep CSVs
├── results/                  # Exported publication figures
└── tests/
    └── test_model.py         # Unit, invariance, statistical & property test suite
```

---

## 5. Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Run test suite
pytest -v

# Regenerate reference datasets and figures
python scripts/generate_artifacts.py

# Launch interactive stakeholder dashboard
streamlit run src/hitlsim/app.py
```

---

## 6. Calibration & Validity Notes

Baseline subtask durations, seam-tracking error rates, and fatigue/trust coefficients represent domain-plausible priors designed for **experimental protocol design, power calculation, and sensitivity analysis**. For empirical deployment claims, calibrate parameters against physical cell logs (ROS 2 / robot controller cycle & override timestamps), physiological workload sensors, and post-shift **NASA-TLX**, **WDQ Autonomy**, and **Jian Trust** instruments as detailed in [`notebooks/study_protocol.ipynb`](notebooks/study_protocol.ipynb).
