# Theoretical Analysis: Assignment 7 — Car Tracking (HMM) & Logic

**Author:** Muzira Joshua Kwizera (Student No. 2500703484)  
**Course:** Makerere University — AI Mini-Projects (CS221 Aligned)

---

## 1. Hidden Markov Models (HMM) & Particle Filtering

### 1.1 Problem Setup

We track the position of another car on a discrete grid.  
- Hidden state $H_t \in \mathcal{S}$ = tile $(r, c)$ occupied by the other car at time $t$.  
- Observation $E_t$ = noisy Euclidean distance measured by a sonar / GPS sensor.  
- Transition model $P(H_t \mid H_{t-1})$ is pre-learned from traffic data.  
- Emission model $P(E_t \mid H_t)$ is a Gaussian centred on the true distance between our car and tile $H_t$, with standard deviation $\sigma$ (sensor noise).

The goal of filtering is to compute the posterior belief
$$
b_t(h) = P(H_t = h \mid e_{1:t})
$$
after every new observation.

### 1.2 Exact Forward Algorithm

The classic forward recurrence is:

$$
b_t(h) \;\propto\; P(e_t \mid h) \sum_{h' \in \mathcal{S}} P(h \mid h') \, b_{t-1}(h')
$$

**Implementation notes (ExactInference class):**
- `elapse_time()` realises the sum over previous states (prediction step).  
- `observe()` multiplies by the Gaussian likelihood and renormalises (update step).  

**Time complexity:**  
One forward step costs $O(|\mathcal{S}|^2)$ in the dense case, or $O(|\mathcal{S}| \cdot k)$ when every tile has at most $k$ outgoing transitions.  
Over $T$ time steps the total cost is therefore $O(T |\mathcal{S}|^2)$.

### 1.3 Particle Filtering

When the grid becomes large, exact inference is too slow.  
Particle Filtering maintains a multiset of $N$ particles $\{h^{(i)}\}_{i=1}^N$ that approximate the posterior.

**Algorithm (one time step):**
1. **Propose / Elapse**  
   $h_t^{(i)} \sim P(H_t \mid h_{t-1}^{(i)})$ for each particle.
2. **Weight / Observe**  
   $w^{(i)} = P(e_t \mid h_t^{(i)})$ (Gaussian likelihood).
3. **Resample**  
   Draw $N$ new particles with replacement proportional to the weights $w^{(i)}$.  
   We use *systematic resampling* (low variance).

**Particle depletion:**  
Without the resampling step, after a few iterations almost all weight concentrates on a single particle. Resampling focuses computational effort on the high-probability regions of the state space.

**Complexity:** $O(N)$ per time step (independent of grid size), which is the main practical advantage over exact inference.

### 1.4 MAP Estimate

Both ExactInference and ParticleFilter expose a `map_estimate()` method that returns
$$
\hat{h}_t = \arg\max_h b_t(h)
$$
(the most probable tile under the current belief).

---

## 2. Propositional Logic, CNF & Resolution

### 2.1 Formula Representation

Formulas are represented as an abstract-syntax tree with the following node types:

| Class     | Meaning          |
|-----------|------------------|
| `Atom`    | propositional variable |
| `Not`     | $\neg \varphi$   |
| `And`     | $\varphi \land \psi$ |
| `Or`      | $\varphi \lor \psi$ |
| `Implies` | $\varphi \to \psi$ |
| `Equiv`   | $\varphi \leftrightarrow \psi$ |

### 2.2 Conversion to Conjunctive Normal Form (CNF)

Any propositional formula can be rewritten as an equivalent conjunction of clauses (disjunctions of literals) by the following sequence of transformations:

1. **Eliminate implications and equivalences**
   $$
   \begin{align*}
   \varphi \to \psi  &\equiv \neg\varphi \lor \psi \\
   \varphi \leftrightarrow \psi &\equiv (\neg\varphi \lor \psi) \land (\neg\psi \lor \varphi)
   \end{align*}
   $$

2. **Push negations inward (Negation Normal Form)** using De Morgan’s laws and double-negation elimination:
   $$
   \begin{align*}
   \neg(\varphi \land \psi) &\equiv \neg\varphi \lor \neg\psi \\
   \neg(\varphi \lor \psi) &\equiv \neg\varphi \land \neg\psi \\
   \neg\neg\varphi &\equiv \varphi
   \end{align*}
   $$

3. **Distribute $\lor$ over $\land$**:
   $$
   \varphi \lor (\psi \land \chi) \equiv (\varphi \lor \psi) \land (\varphi \lor \chi)
   $$

The final result is a set of clauses, each clause being a frozenset of string literals (e.g. `{"P", "~Q"}`).

### 2.3 Resolution Refutation

**Resolution rule.**  
From the two clauses $(A \lor p)$ and $(B \lor \neg p)$ we may derive the resolvent $(A \lor B)$.

**Soundness.**  
If both parent clauses are true under a truth assignment, then the resolvent must also be true, regardless of the truth value of $p$.

**Refutation completeness (Robinson’s theorem).**  
A set of clauses is unsatisfiable if and only if the empty clause $\square$ can be derived by a finite sequence of resolution steps.

**Decision procedure used in the code:**
$$
\text{KB} \models \alpha \quad\Longleftrightarrow\quad \text{KB} \cup \{\neg\alpha\} \text{ is unsatisfiable}
$$
i.e., we convert $\text{KB} \land \neg\alpha$ to CNF and keep resolving until either the empty clause appears (entailment holds) or a fixed-point is reached (entailment does not hold).

---

## 3. Summary of Implemented Components

| Component              | File / Class              | Key Methods                          |
|------------------------|---------------------------|--------------------------------------|
| Exact Forward HMM      | `ExactInference`          | `observe`, `elapse_time`, `map_estimate` |
| Particle Filter        | `ParticleFilter`          | `observe`, `elapse_time`, `map_estimate` |
| CNF conversion         | `to_cnf`                  | full pipeline (implications → NNF → CNF) |
| Theorem prover         | `resolution_entails`      | resolution refutation                |

All components are unit-tested and pass the provided test suite.
