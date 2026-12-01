# How to Test — Assignment 7: Car Tracking & Logic

**Author:** Muzira Joshua Kwizera (Student No. 2500703484)  
**Module:** `assignments/07_car_tracking/`

---

## 1. Run the Unit Test Suite

```bash
python test_car_tracking.py
```

### Expected Output
```text
Testing ExactInference (Forward HMM)...
  [PASS] ExactInference MAP=..., True=..., Err=...
Testing ParticleFilter...
  [PASS] ParticleFilter MAP=..., True=..., Err=...
Testing Propositional Logic to_cnf...
  [PASS] CNF transformation verified.
Testing resolution_entails (Modus Ponens & Contrapositive)...
  [PASS] Resolution theorem prover verified.

ALL CAR TRACKING & LOGIC TESTS PASSED!
```

If any test fails, the script will raise an `AssertionError` with details.

---

## 2. Run Benchmark Experiments

```bash
python run_car_tracking_experiments.py
```

This script:
- Compares localisation error of ExactInference vs ParticleFilter over a short trajectory.
- Demonstrates the propositional logic engine on a few classic inference problems (Modus Ponens, Contrapositive, etc.).

---

## 3. What the Tests Cover

| Component              | What is verified                                      |
|------------------------|-------------------------------------------------------|
| `ExactInference`       | Correct Bayesian update + transition update + MAP     |
| `ParticleFilter`       | Importance weighting, systematic resampling, MAP      |
| `to_cnf`               | Full CNF conversion pipeline                          |
| `resolution_entails`   | Resolution refutation on known valid / invalid queries|

---

## 4. Manual Sanity Checks (optional)

You can also import the classes interactively:

```python
from submission_car_tracking import ExactInference, ParticleFilter, Atom, Implies, resolution_entails

# Quick logic check
P, Q = Atom("P"), Atom("Q")
kb = [Implies(P, Q), P]
print(resolution_entails(kb, Q))   # should print True
```

---

All tests are deterministic (ParticleFilter uses a fixed random seed) so results are reproducible.
