# Assignment 7: Car Tracking (HMM & Particle Filtering) + Propositional Logic

**Assigned Member:** Muzira Joshua Kwizera (Student No. 2500703484)  
**Reference:** Stanford CS221-aligned mini-project

---

## Objectives

### 1. Programming Tasks

#### A. Exact HMM Inference (`ExactInference`)
- Maintain a discrete belief distribution \( B(r, c) \) over a 2-D grid.
- `observe(obs_r, obs_c, observed_dist)` — Bayesian update using a Gaussian sensor model.
- `elapse_time()` — Forward transition update according to a learned transition model.
- `map_estimate()` — Return the most probable tile under the current belief.

#### B. Particle Filtering (`ParticleFilter`)
- Approximate the same posterior with \( N \) particles.
- Importance weighting + **systematic resampling** to avoid particle depletion.
- Same public interface as ExactInference (`observe`, `elapse_time`, `map_estimate`, `get_belief`).

#### C. Propositional Logic Engine
- AST classes: `Atom`, `Not`, `And`, `Or`, `Implies`, `Equiv`.
- `to_cnf(formula)` — Full conversion pipeline (eliminate implications → NNF → CNF).
- `resolution_entails(kb, query)` — Resolution refutation theorem prover.

### 2. Theoretical Tasks
1. Forward algorithm recurrence and complexity \( O(T |\mathcal{S}|^2) \).
2. Particle depletion and the role of importance resampling.
3. CNF transformation steps and soundness / completeness of Resolution.

---

## File Structure

```
07_car_tracking/
├── submission_car_tracking.py      # Main implementation (ExactInference + ParticleFilter + Logic)
├── car_tracking_engine.py          # 2-D grid simulator with noisy distance readings
├── test_car_tracking.py            # Automated unit tests
├── run_car_tracking_experiments.py # Benchmarks + logic demo
├── theoretical_car_tracking.md     # Written theoretical analysis
├── README.md                       # This file
└── HOW_TO_TEST.md                  # Quick verification guide
```

---

## Quick Start

```bash
# Run all unit tests
python test_car_tracking.py

# Run experiments / benchmarks
python run_car_tracking_experiments.py
```

Expected test output:
```
Testing ExactInference (Forward HMM)...     [PASS]
Testing ParticleFilter...                   [PASS]
Testing Propositional Logic to_cnf...       [PASS]
Testing resolution_entails ...              [PASS]

ALL CAR TRACKING & LOGIC TESTS PASSED!
```

---

## Design Notes

- Both trackers share the same transition model and Gaussian emission model.
- ParticleFilter uses systematic resampling (low variance) and gracefully re-initialises if all particle weights become zero.
- The logic engine implements the classical resolution algorithm and returns `True` exactly when the empty clause is derived.
