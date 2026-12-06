# hitl-cobot-agency-sim

Human-in-the-loop industrial task-allocation & augmentation simulator for a collaborative
assembly/welding cell. Quantifies trade-offs between **worker agency, cognitive load and productivity**
across three AI-assistance regimes (motivated by NWA AUGMENT's questions on how workers shape AI/robotics):

| Regime | Agency | Behaviour |
|---|---|---|
| `algorithm_led` | low | AI schedules and paces tasks rigidly |
| `advisory_shared` | medium | AI recommends with confidence; worker approves/overrides |
| `worker_configured` | high | Worker sets confidence threshold and delegates repetitive subtasks |

## Contents
- `src/hitlsim/model.py` – SimPy discrete-event model (throughput, errors, override latency, fatigue & trust dynamics)
- `src/hitlsim/experiment.py` – crossover study design (operators × regimes, random operator skill/fatigue susceptibility)
- `src/hitlsim/analysis.py` – ANOVA, Tukey HSD, mixed-effects models, power analysis, Pareto front
- `src/hitlsim/app.py` – Streamlit stakeholder dashboard
- `notebooks/study_protocol.ipynb` – protocol-style analysis notebook

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest
streamlit run src/hitlsim/app.py
```

## Caveats
Parameters are plausible assumptions, not empirically calibrated; the model is for hypothesis
generation and study design. Calibrate with field data (e.g. NASA-TLX, trust scales) before drawing conclusions.
