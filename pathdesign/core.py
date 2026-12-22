"""Path-space inverse design on a small Markov landscape, exactly.

Explicit reconstruction of the mechanism in arXiv:2612.35030 (abstract
only): kinetic observables (branching probabilities, first-passage times)
are properties of a trajectory ensemble; differentiating individual
trajectories gives nothing, but differentiating the statistical weight of
each trajectory -- path reweighting -- gives exact gradients for any
differentiable parameterisation of the dynamics.

Model: a Markov chain with a start state, two intermediate states and
three absorbing wells.  Each directed edge e carries a base weight b_e
and an integer feature vector A_e in {-1, 0, 1}^d.  With parameters
theta (log-scale), the edge weight is b_e * exp(A_e . theta) and the
transition probability normalises over outgoing edges.  With rational
multiplicative factors r_j = exp(theta_j) every branching probability
and every score-function gradient

    d/dtheta_j E[f(path)] = E[ f(path) * score_j(path) ],
    score_j = sum over steps (A_{e,j} - E_{state}[A_{.,j}])

is an exact Fraction.  Both are computed by dynamic programming over
states (aggregating probability mass and probability-weighted score),
which is exact and polynomial in the horizon; full path enumeration is
kept for small horizons as an independent oracle.
"""

import math
import random
from fractions import Fraction

START = 0
INTERMEDIATE = (1, 2)
WELLS = (3, 4, 5)

# (src, dst, base weight).  Wells are absorbing (no outgoing edges).
BASE_EDGES = [
    (0, 1, Fraction(1)), (0, 2, Fraction(1)),
    (1, 1, Fraction(2)), (1, 2, Fraction(1)),
    (1, 3, Fraction(1)), (1, 4, Fraction(1)),
    (2, 2, Fraction(2)), (2, 1, Fraction(1)),
    (2, 4, Fraction(1)), (2, 5, Fraction(1)),
]


def make_features(n_edges, dim, seed=7):
    """Deterministic pseudo-random A_e in {-1,0,1}^dim."""
    rng = random.Random(seed)
    return [tuple(rng.choice((-1, 0, 1)) for _ in range(dim))
            for _ in range(n_edges)]


class Landscape:
    """Markov landscape with feature-parameterised edge weights."""

    def __init__(self, dim=6, seed=7, edges=None, features=None):
        self.edges = list(edges) if edges is not None else list(BASE_EDGES)
        self.dim = dim
        self.features = (features if features is not None
                         else make_features(len(self.edges), dim, seed))
        self.outgoing = {}
        for i, (s, _d, _b) in enumerate(self.edges):
            self.outgoing.setdefault(s, []).append(i)

    # -- exact rational mode: factors r_j are Fractions -------------------
    def transition_probs_exact(self, factors):
        probs = {}
        for s, idxs in self.outgoing.items():
            weights = []
            for i in idxs:
                w = self.edges[i][2]
                for a, r in zip(self.features[i], factors):
                    if a == 1:
                        w *= r
                    elif a == -1:
                        w /= r
                weights.append(w)
            total = sum(weights)
            for i, w in zip(idxs, weights):
                probs[i] = w / total
        return probs

    def _dp_exact(self, factors, horizon):
        """Forward DP aggregating (mass, mass-weighted score) per state.

        Returns (well_p, unresolved, well_grad, mfpt) with Fractions.
        mfpt is E[min(T, horizon)].
        """
        probs = self.transition_probs_exact(factors)
        mean_a = {s: [sum(probs[k] * self.features[k][j] for k in idxs)
                      for j in range(self.dim)]
                  for s, idxs in self.outgoing.items()}
        mass = {START: Fraction(1)}
        wscore = {START: [Fraction(0)] * self.dim}
        well_p = {w: Fraction(0) for w in WELLS}
        well_grad = {w: [Fraction(0)] * self.dim for w in WELLS}
        mfpt = Fraction(0)
        for _step in range(horizon):
            if not mass:
                break
            mfpt += sum(mass.values())  # survival contribution
            new_mass, new_wscore = {}, {}
            for s, m in mass.items():
                for i in self.outgoing[s]:
                    p = probs[i]
                    dst = self.edges[i][1]
                    delta = [self.features[i][j] - mean_a[s][j]
                             for j in range(self.dim)]
                    contrib = [p * (wscore[s][j] + m * delta[j])
                               for j in range(self.dim)]
                    if dst in WELLS:
                        well_p[dst] += m * p
                        for j in range(self.dim):
                            well_grad[dst][j] += contrib[j]
                    else:
                        new_mass[dst] = new_mass.get(dst, Fraction(0)) + m * p
                        cur = new_wscore.setdefault(
                            dst, [Fraction(0)] * self.dim)
                        for j in range(self.dim):
                            cur[j] += contrib[j]
            mass, wscore = new_mass, new_wscore
        unresolved = sum(mass.values(), Fraction(0))
        return well_p, unresolved, well_grad, mfpt

    def branching_exact(self, factors, horizon=40):
        well_p, unresolved, _g, _m = self._dp_exact(factors, horizon)
        return well_p, unresolved

    def gradient_exact(self, factors, well, horizon=40):
        _p, _u, grads, _m = self._dp_exact(factors, horizon)
        return grads[well]

    def mfpt_exact(self, factors, horizon=40):
        return self._dp_exact(factors, horizon)[3]

    def enumerate_paths(self, factors, horizon=8):
        """All paths (oracle for small horizons): (edges, prob, end)."""
        probs = self.transition_probs_exact(factors)
        out = []

        def rec(state, path, p):
            if state in WELLS or len(path) >= horizon:
                out.append((tuple(path), p, state))
                return
            for i in self.outgoing[state]:
                rec(self.edges[i][1], path + [i], p * probs[i])

        rec(START, [], Fraction(1))
        return out

    def score_exact(self, path, factors):
        probs = self.transition_probs_exact(factors)
        mean_a = {s: [sum(probs[k] * self.features[k][j] for k in idxs)
                      for j in range(self.dim)]
                  for s, idxs in self.outgoing.items()}
        score = [Fraction(0)] * self.dim
        for i in path:
            s = self.edges[i][0]
            for j in range(self.dim):
                score[j] += self.features[i][j] - mean_a[s][j]
        return score

    # -- float mode --------------------------------------------------------
    def transition_probs(self, theta):
        probs = {}
        for s, idxs in self.outgoing.items():
            weights = []
            for i in idxs:
                logw = math.log(float(self.edges[i][2])) + sum(
                    a * t for a, t in zip(self.features[i], theta))
                weights.append(math.exp(logw))
            total = sum(weights)
            for i, w in zip(idxs, weights):
                probs[i] = w / total
        return probs

    def branching_and_grad(self, theta, horizon=40):
        """Float (well probs, unresolved, well gradients) via DP."""
        probs = self.transition_probs(theta)
        mean_a = {s: [sum(probs[k] * self.features[k][j] for k in idxs)
                      for j in range(self.dim)]
                  for s, idxs in self.outgoing.items()}
        mass = {START: 1.0}
        wscore = {START: [0.0] * self.dim}
        well_p = {w: 0.0 for w in WELLS}
        well_grad = {w: [0.0] * self.dim for w in WELLS}
        for _step in range(horizon):
            if not mass:
                break
            new_mass, new_wscore = {}, {}
            for s, m in mass.items():
                for i in self.outgoing[s]:
                    p = probs[i]
                    dst = self.edges[i][1]
                    contrib = [p * (wscore[s][j] + m * (
                        self.features[i][j] - mean_a[s][j]))
                        for j in range(self.dim)]
                    if dst in WELLS:
                        well_p[dst] += m * p
                        for j in range(self.dim):
                            well_grad[dst][j] += contrib[j]
                    else:
                        new_mass[dst] = new_mass.get(dst, 0.0) + m * p
                        cur = new_wscore.setdefault(dst, [0.0] * self.dim)
                        for j in range(self.dim):
                            cur[j] += contrib[j]
            mass, wscore = new_mass, new_wscore
        return well_p, sum(mass.values()), well_grad


    def mfpt_and_grad(self, theta, horizon=40):
        """Float E[min(T,horizon)] and its exact DP gradient.

        d/dtheta of the survival mass at each step is the aggregated
        probability-weighted score, so the MFPT gradient is the sum of
        those aggregates over steps.
        """
        probs = self.transition_probs(theta)
        mean_a = {s: [sum(probs[k] * self.features[k][j] for k in idxs)
                      for j in range(self.dim)]
                  for s, idxs in self.outgoing.items()}
        mass = {START: 1.0}
        wscore = {START: [0.0] * self.dim}
        mfpt = 0.0
        grad = [0.0] * self.dim
        for _step in range(horizon):
            if not mass:
                break
            mfpt += sum(mass.values())
            for s in mass:
                for j in range(self.dim):
                    grad[j] += wscore[s][j]
            new_mass, new_wscore = {}, {}
            for s, m in mass.items():
                for i in self.outgoing[s]:
                    dst = self.edges[i][1]
                    if dst in WELLS:
                        continue
                    p = probs[i]
                    new_mass[dst] = new_mass.get(dst, 0.0) + m * p
                    cur = new_wscore.setdefault(dst, [0.0] * self.dim)
                    for j in range(self.dim):
                        cur[j] += p * (wscore[s][j] + m * (
                            self.features[i][j] - mean_a[s][j]))
            mass, wscore = new_mass, new_wscore
        return mfpt, grad

    def sample_paths(self, theta, n, seed=0, horizon=40):
        rng = random.Random(seed)
        probs = self.transition_probs(theta)
        out = []
        for _ in range(n):
            state, path = START, []
            while state not in WELLS and len(path) < horizon:
                idxs = self.outgoing[state]
                x, acc, chosen = rng.random(), 0.0, idxs[-1]
                for i in idxs:
                    acc += probs[i]
                    if x <= acc:
                        chosen = i
                        break
                path.append(chosen)
                state = self.edges[chosen][1]
            out.append((tuple(path), state))
        return out

    def log_path_prob(self, path, theta, probs=None):
        if probs is None:
            probs = self.transition_probs(theta)
        return sum(math.log(probs[i]) for i in path)

    def score_float(self, path, theta, probs=None):
        if probs is None:
            probs = self.transition_probs(theta)
        mean_a = {s: [sum(probs[k] * self.features[k][j] for k in idxs)
                      for j in range(self.dim)]
                  for s, idxs in self.outgoing.items()}
        score = [0.0] * self.dim
        for i in path:
            s = self.edges[i][0]
            for j in range(self.dim):
                score[j] += self.features[i][j] - mean_a[s][j]
        return score


def optimise(landscape, loss_and_grad, steps=300, lr=0.3, theta0=None):
    """Gradient descent with momentum; returns (theta, loss history)."""
    theta = list(theta0) if theta0 is not None else [0.0] * landscape.dim
    vel = [0.0] * landscape.dim
    history = []
    for _ in range(steps):
        loss, grad = loss_and_grad(theta)
        history.append(loss)
        for j in range(landscape.dim):
            vel[j] = 0.9 * vel[j] - lr * grad[j]
            theta[j] += vel[j]
    return theta, history


def target_loss(landscape, well):
    def f(theta):
        probs, _u, grads = landscape.branching_and_grad(theta)
        p = max(probs[well], 1e-12)
        return -math.log(p), [-g / p for g in grads[well]]
    return f


def split_loss(landscape, targets):
    """Squared error vs prescribed branching proportions."""
    def f(theta):
        probs, _u, grads = landscape.branching_and_grad(theta)
        loss, grad = 0.0, [0.0] * landscape.dim
        for w, t in targets.items():
            diff = probs[w] - t
            loss += diff * diff
            for j in range(landscape.dim):
                grad[j] += 2 * diff * grads[w][j]
        return loss, grad
    return f


def optimise_plain(landscape, loss_and_grad, steps=500, lr=1.0, theta0=None):
    """Plain gradient descent (no momentum: momentum overshoots splits)."""
    theta = list(theta0) if theta0 is not None else [0.0] * landscape.dim
    history = []
    for _ in range(steps):
        loss, grad = loss_and_grad(theta)
        history.append(loss)
        theta = [t - lr * g for t, g in zip(theta, grad)]
    return theta, history


def optimise_budget(landscape, loss_and_grad, budget, steps=200, lr=0.3):
    """Momentum descent projected onto the L2 ball of radius budget."""
    theta = [0.0] * landscape.dim
    vel = [0.0] * landscape.dim
    for _ in range(steps):
        _loss, grad = loss_and_grad(theta)
        for j in range(landscape.dim):
            vel[j] = 0.9 * vel[j] - lr * grad[j]
            theta[j] += vel[j]
        norm = math.sqrt(sum(t * t for t in theta))
        if norm > budget:
            theta = [t * budget / norm for t in theta]
    return theta
