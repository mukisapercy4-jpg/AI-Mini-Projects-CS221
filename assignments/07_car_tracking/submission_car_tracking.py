"""
Assignment 7: Car Tracking (HMM & Particle Filtering) + Propositional Logic
==========================================================================
Author : Muzira Joshua Kwizera (Student No. 2500703484)
Course : AI Mini-Projects (CS221-aligned)

This module implements:

1. ExactInference  – exact forward algorithm for a discrete-grid HMM
2. ParticleFilter  – sequential Monte-Carlo approximation of the same posterior
3. Propositional Logic engine – AST, CNF conversion, and Resolution refutation

All public methods are fully documented for readability and grading.
"""

from __future__ import annotations

import collections
import math
import random
from typing import Dict, FrozenSet, List, Set, Tuple


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def gaussian_pdf(mean: float, std: float, x: float) -> float:
    """
    Evaluate the probability density of a univariate Gaussian N(mean, std²) at x.

    Parameters
    ----------
    mean : float
        Mean of the Gaussian.
    std  : float
        Standard deviation (must be > 0).
    x    : float
        Point at which the density is evaluated.

    Returns
    -------
    float
        The density value p(x).
    """
    var = std * std
    return math.exp(-((x - mean) ** 2) / (2.0 * var)) / math.sqrt(2.0 * math.pi * var)


# ===========================================================================
# PART 1 – Exact HMM Inference
# ===========================================================================

class ExactInference:
    """
    Exact Forward algorithm for a Hidden Markov Model on a discrete 2-D grid.

    The state space is the set of tiles {(r, c) | 0 ≤ r < rows, 0 ≤ c < cols}.
    Belief is maintained as a normalised probability mass function over tiles.

    Parameters
    ----------
    rows, cols : int
        Grid dimensions.
    transition_probs : dict
        Mapping  old_tile → {new_tile → P(new | old)}.
    sensor_std : float
        Standard deviation of the noisy distance sensor (Gaussian).
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        transition_probs: Dict[Tuple[int, int], Dict[Tuple[int, int], float]],
        sensor_std: float = 1.0,
    ):
        self.rows = rows
        self.cols = cols
        self.transition_probs = transition_probs
        self.sensor_std = sensor_std

        # Initialise with a uniform prior over all tiles
        uniform = 1.0 / (rows * cols)
        self.belief: Dict[Tuple[int, int], float] = {
            (r, c): uniform for r in range(rows) for c in range(cols)
        }

    def _normalize(self) -> None:
        """
        Normalise the belief so that it sums to 1.
        Falls back to a uniform distribution if the total mass is zero
        (numerical underflow or impossible observation).
        """
        total = sum(self.belief.values())
        if total == 0.0:
            uniform = 1.0 / (self.rows * self.cols)
            for k in self.belief:
                self.belief[k] = uniform
        else:
            for k in self.belief:
                self.belief[k] /= total

    def observe(self, obs_r: int, obs_c: int, observed_dist: float) -> None:
        """
        Bayesian observation update (emission step).

            b'(s)  ∝  b(s) · P(observed_dist | s)

        where the emission model is a Gaussian centred on the Euclidean
        distance between the observer (obs_r, obs_c) and the tile s.

        Parameters
        ----------
        obs_r, obs_c : int
            Row and column of the observing agent.
        observed_dist : float
            Noisy distance reading returned by the sensor.
        """
        for (r, c) in self.belief:
            true_dist = math.hypot(r - obs_r, c - obs_c)
            likelihood = gaussian_pdf(true_dist, self.sensor_std, observed_dist)
            self.belief[(r, c)] *= likelihood
        self._normalize()

    def elapse_time(self) -> None:
        """
        Forward transition update (prediction step).

            b'(s')  =  Σ_s  b(s) · P(s' | s)

        Uses the pre-computed transition model.  Tiles that never appear
        as a destination receive probability 0.
        """
        new_belief: Dict[Tuple[int, int], float] = collections.defaultdict(float)

        for s, prob in self.belief.items():
            if prob == 0.0:
                continue
            # Propagate probability mass according to the transition kernel
            for nxt, t_prob in self.transition_probs[s].items():
                new_belief[nxt] += prob * t_prob

        # Guarantee every tile is present (even if its mass is zero)
        self.belief = {
            (r, c): new_belief.get((r, c), 0.0)
            for r in range(self.rows)
            for c in range(self.cols)
        }
        self._normalize()

    def get_belief(self) -> Dict[Tuple[int, int], float]:
        """Return a shallow copy of the current normalised belief."""
        return dict(self.belief)

    def map_estimate(self) -> Tuple[int, int]:
        """Return the Maximum-A-Posteriori tile under the current belief."""
        return max(self.belief, key=self.belief.get)


# ===========================================================================
# PART 1b – Particle Filter
# ===========================================================================

class ParticleFilter:
    """
    Sequential Monte-Carlo (Particle Filter) approximation of the HMM posterior.

    Maintains a multiset of `num_particles` particles.  Each particle is a
    discrete tile (r, c).  After every observation the particles are
    importance-weighted by the emission likelihood and then systematically
    resampled to combat particle depletion.

    Parameters
    ----------
    rows, cols : int
        Grid dimensions.
    transition_probs : dict
        Same transition model used by ExactInference.
    sensor_std : float
        Sensor noise standard deviation.
    num_particles : int
        Number of particles (higher → better approximation, slower).
    seed : int
        Random seed for reproducibility.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        transition_probs: Dict[Tuple[int, int], Dict[Tuple[int, int], float]],
        sensor_std: float = 1.0,
        num_particles: int = 500,
        seed: int = 42,
    ):
        self.rows = rows
        self.cols = cols
        self.transition_probs = transition_probs
        self.sensor_std = sensor_std
        self.num_particles = num_particles
        self.rng = random.Random(seed)

        # Initialise particles uniformly at random over the grid
        self.particles: collections.Counter = collections.Counter(
            (self.rng.randrange(rows), self.rng.randrange(cols))
            for _ in range(num_particles)
        )

    def observe(self, obs_r: int, obs_c: int, observed_dist: float) -> None:
        """
        Importance weighting + systematic resampling.

        1. Weight every existing particle by the Gaussian likelihood of the
           observed distance.
        2. If all weights vanish (degenerate observation), re-initialise
           uniformly.
        3. Otherwise draw `num_particles` new particles with replacement
           using systematic resampling (low variance).
        """
        # --- Importance weights ------------------------------------------------
        weighted: Dict[Tuple[int, int], float] = {}
        for (r, c), count in self.particles.items():
            true_dist = math.hypot(r - obs_r, c - obs_c)
            weighted[(r, c)] = count * gaussian_pdf(true_dist, self.sensor_std, observed_dist)

        total = sum(weighted.values())
        if total == 0.0:
            # Complete particle death – restart from uniform
            self.particles = collections.Counter(
                (self.rng.randrange(self.rows), self.rng.randrange(self.cols))
                for _ in range(self.num_particles)
            )
            return

        # --- Systematic resampling --------------------------------------------
        states = list(weighted.keys())
        probs = [weighted[s] / total for s in states]

        # Build CDF
        cdf = []
        running = 0.0
        for p in probs:
            running += p
            cdf.append(running)
        cdf[-1] = 1.0  # numerical safety

        step = 1.0 / self.num_particles
        u0 = self.rng.random() * step
        new_particles: collections.Counter = collections.Counter()
        idx = 0
        for i in range(self.num_particles):
            u = u0 + i * step
            while u > cdf[idx]:
                idx += 1
            new_particles[states[idx]] += 1

        self.particles = new_particles

    def elapse_time(self) -> None:
        """
        Proposal / prediction step.

        Each particle is independently moved according to the transition
        model.  Multiple particles that occupy the same tile are handled
        by drawing that many independent successors.
        """
        new_particles: collections.Counter = collections.Counter()
        for state, count in self.particles.items():
            trans = self.transition_probs[state]
            nxt_states = list(trans.keys())
            nxt_probs = list(trans.values())
            # Draw `count` independent next states
            chosen = self.rng.choices(nxt_states, weights=nxt_probs, k=count)
            new_particles.update(chosen)
        self.particles = new_particles

    def get_belief(self) -> Dict[Tuple[int, int], float]:
        """
        Convert the current particle multiset into a normalised probability
        distribution (only tiles that contain at least one particle appear).
        """
        total = sum(self.particles.values())
        if total == 0:
            return {}
        return {s: cnt / total for s, cnt in self.particles.items()}

    def map_estimate(self) -> Tuple[int, int]:
        """Return the tile that currently contains the largest number of particles."""
        return max(self.particles, key=self.particles.get)


# ===========================================================================
# PART 2 – Propositional Logic, CNF & Resolution
# ===========================================================================

class Formula:
    """Abstract base class for propositional formulas (AST nodes)."""
    pass


class Atom(Formula):
    """Atomic proposition identified by a string name."""

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return self.name

    def __eq__(self, other) -> bool:
        return isinstance(other, Atom) and self.name == other.name

    def __hash__(self) -> int:
        return hash(("Atom", self.name))


class Not(Formula):
    """Logical negation ¬φ."""

    def __init__(self, arg: Formula):
        self.arg = arg

    def __repr__(self) -> str:
        return f"~{self.arg}"


class And(Formula):
    """Conjunction φ ∧ ψ."""

    def __init__(self, left: Formula, right: Formula):
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"({self.left} & {self.right})"


class Or(Formula):
    """Disjunction φ ∨ ψ."""

    def __init__(self, left: Formula, right: Formula):
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"({self.left} | {self.right})"


class Implies(Formula):
    """Implication φ → ψ."""

    def __init__(self, left: Formula, right: Formula):
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"({self.left} -> {self.right})"


class Equiv(Formula):
    """Biconditional φ ↔ ψ."""

    def __init__(self, left: Formula, right: Formula):
        self.left = left
        self.right = right

    def __repr__(self) -> str:
        return f"({self.left} <-> {self.right})"


# ---- CNF conversion helpers ------------------------------------------------

def _eliminate_implications(f: Formula) -> Formula:
    """
    Rewrite → and ↔ using only ¬, ∧, ∨.

        φ → ψ   ≡  ¬φ ∨ ψ
        φ ↔ ψ   ≡  (¬φ ∨ ψ) ∧ (¬ψ ∨ φ)
    """
    if isinstance(f, Atom):
        return f
    if isinstance(f, Not):
        return Not(_eliminate_implications(f.arg))
    if isinstance(f, And):
        return And(_eliminate_implications(f.left), _eliminate_implications(f.right))
    if isinstance(f, Or):
        return Or(_eliminate_implications(f.left), _eliminate_implications(f.right))
    if isinstance(f, Implies):
        return Or(Not(_eliminate_implications(f.left)), _eliminate_implications(f.right))
    if isinstance(f, Equiv):
        l = _eliminate_implications(f.left)
        r = _eliminate_implications(f.right)
        return And(Or(Not(l), r), Or(Not(r), l))
    raise TypeError(f"Unknown formula type: {type(f)}")


def _push_negations(f: Formula) -> Formula:
    """
    Push negations inward until they apply only to atoms (Negation Normal Form).

    Uses De Morgan’s laws and double-negation elimination.
    """
    if isinstance(f, Atom):
        return f
    if isinstance(f, Not):
        inner = f.arg
        if isinstance(inner, Atom):
            return f                                   # already literal
        if isinstance(inner, Not):
            return _push_negations(inner.arg)          # ¬¬φ ≡ φ
        if isinstance(inner, And):
            # ¬(φ ∧ ψ) ≡ ¬φ ∨ ¬ψ
            return Or(_push_negations(Not(inner.left)), _push_negations(Not(inner.right)))
        if isinstance(inner, Or):
            # ¬(φ ∨ ψ) ≡ ¬φ ∧ ¬ψ
            return And(_push_negations(Not(inner.left)), _push_negations(Not(inner.right)))
    if isinstance(f, And):
        return And(_push_negations(f.left), _push_negations(f.right))
    if isinstance(f, Or):
        return Or(_push_negations(f.left), _push_negations(f.right))
    raise TypeError(f"Unexpected formula in NNF conversion: {f}")


def _distribute_or(a: Formula, b: Formula) -> Formula:
    """
    Distribute ∨ over ∧ so that the result is a conjunction of disjunctions.

        (φ ∧ ψ) ∨ χ  ≡  (φ ∨ χ) ∧ (ψ ∨ χ)
    """
    if isinstance(a, And):
        return And(_distribute_or(a.left, b), _distribute_or(a.right, b))
    if isinstance(b, And):
        return And(_distribute_or(a, b.left), _distribute_or(a, b.right))
    return Or(a, b)


def _to_cnf_ast(f: Formula) -> Formula:
    """Recursively turn a formula already in NNF into an equivalent CNF AST."""
    if isinstance(f, (Atom, Not)):
        return f
    if isinstance(f, And):
        return And(_to_cnf_ast(f.left), _to_cnf_ast(f.right))
    if isinstance(f, Or):
        return _distribute_or(_to_cnf_ast(f.left), _to_cnf_ast(f.right))
    raise TypeError(f"Unexpected formula in CNF conversion: {f}")


def _extract_clauses(f: Formula) -> Set[FrozenSet[str]]:
    """
    Flatten a CNF AST into a set of clauses.
    Each clause is a frozenset of string literals (e.g. {"P", "~Q"}).
    """
    if isinstance(f, And):
        return _extract_clauses(f.left) | _extract_clauses(f.right)

    def _literals(sub: Formula) -> Set[str]:
        if isinstance(sub, Or):
            return _literals(sub.left) | _literals(sub.right)
        if isinstance(sub, Atom):
            return {sub.name}
        if isinstance(sub, Not) and isinstance(sub.arg, Atom):
            return {f"~{sub.arg.name}"}
        raise TypeError(f"Non-literal found inside a clause: {sub}")

    return {frozenset(_literals(f))}


def to_cnf(f: Formula) -> Set[FrozenSet[str]]:
    """
    Convert an arbitrary propositional Formula into Conjunctive Normal Form.

    Returns
    -------
    set of frozenset[str]
        A set of clauses; each clause is a frozenset of literals.
        Example: {frozenset({"P", "~Q"}), frozenset({"R"})}
    """
    nnf = _push_negations(_eliminate_implications(f))
    cnf_ast = _to_cnf_ast(nnf)
    return _extract_clauses(cnf_ast)


# ---- Resolution ------------------------------------------------------------

def _negate_literal(lit: str) -> str:
    """Return the complementary literal of `lit`."""
    return lit[1:] if lit.startswith("~") else f"~{lit}"


def resolution_entails(kb: List[Formula], query: Formula) -> bool:
    """
    Decide whether KB ⊨ query by Resolution Refutation.

    Algorithm
    ---------
    1. Convert KB ∪ {¬query} to CNF.
    2. Repeatedly resolve pairs of clauses.
    3. If the empty clause □ is derived, the query is entailed.
    4. If a fixed-point is reached without □, the query is not entailed.

    Parameters
    ----------
    kb : list of Formula
        Knowledge base (assumed consistent).
    query : Formula
        The formula we wish to prove.

    Returns
    -------
    bool
        True  if KB ⊨ query,
        False otherwise.
    """
    # Start with the CNF of the knowledge base plus the negated query
    clauses: Set[FrozenSet[str]] = set()
    for f in kb:
        clauses |= to_cnf(f)
    clauses |= to_cnf(Not(query))

    new_clauses: Set[FrozenSet[str]] = set()
    while True:
        clause_list = list(clauses)
        n = len(clause_list)
        for i in range(n):
            for j in range(i + 1, n):
                c1, c2 = clause_list[i], clause_list[j]
                for lit in c1:
                    comp = _negate_literal(lit)
                    if comp in c2:
                        # Resolve on lit
                        resolvent = (c1 - {lit}) | (c2 - {comp})
                        if not resolvent:          # empty clause → contradiction
                            return True
                        new_clauses.add(frozenset(resolvent))
        # Fixed-point: no new clauses were generated
        if new_clauses.issubset(clauses):
            return False
        clauses |= new_clauses
