"""Eight benchmark tables for pathdesign-lab (stdlib only)."""

import math
import random
import statistics
from fractions import Fraction

from pathdesign.core import (BASE_EDGES, WELLS, Landscape, optimise,
                             optimise_budget, optimise_plain, split_loss,
                             target_loss)


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def table1_gradient_exactness():
    print("== 1. Exact score gradient vs finite difference ==")
    ls = Landscape(dim=6)
    wells, unres = ls.branching_exact([Fraction(1)] * 6, horizon=60)
    print("baseline branching (exact DP, horizon 60):",
          {w: round(float(wells[w]), 6) for w in WELLS},
          "unresolved", float(unres))
    print("baseline MFPT:", round(float(ls.mfpt_exact([Fraction(1)] * 6, 60)), 6))
    grad = ls.gradient_exact([Fraction(1)] * 6, 3, horizon=60)
    print("exact gradient dP(well3)/dtheta at theta=0:",
          [round(float(g), 6) for g in grad])
    theta = [0.1, -0.2, 0.0, 0.3, -0.1, 0.2]
    _p, _u, grads = ls.branching_and_grad(theta)
    errs = []
    for j in range(6):
        h = 1e-6
        tp, tm = theta[:], theta[:]
        tp[j] += h
        tm[j] -= h
        fd = (ls.branching_and_grad(tp)[0][3]
              - ls.branching_and_grad(tm)[0][3]) / (2 * h)
        errs.append(abs(fd - grads[3][j]))
    print("max |score gradient - central FD| at generic theta:",
          f"{max(errs):.3e}")
    print("differentiating a single trajectory indicator: 0 a.e. "
          "(piecewise constant in theta)")


def table2_steering_budget():
    print("\n== 2. Steering to well 3 (>98%) under parameter-norm budget ==")
    print("dim | budget 0.5  1.0  2.0  3.0  5.0   (P(well3) after 200 steps)")
    for dim in (2, 6, 12, 24, 40):
        ls = Landscape(dim=dim)
        row = []
        for budget in (0.5, 1.0, 2.0, 3.0, 5.0):
            theta = optimise_budget(ls, target_loss(ls, 3), budget)
            row.append(ls.branching_and_grad(theta)[0][3])
        print(dim, "|", " ".join(f"{p:.4f}" for p in row))


def table3_splits():
    print("\n== 3. Prescribed branching splits (dim=12, plain GD lr=1, 500 steps) ==")
    for targets in ({3: 0.5, 4: 0.3, 5: 0.2}, {3: 0.9, 4: 0.05, 5: 0.05},
                    {3: 0.1, 4: 0.1, 5: 0.8}, {3: 0.98, 4: 0.01, 5: 0.01},
                    {3: 1 / 3, 4: 1 / 3, 5: 1 / 3}):
        ls = Landscape(dim=12)
        theta, _h = optimise_plain(ls, split_loss(ls, targets),
                                   steps=500, lr=1.0)
        probs, _u, _g = ls.branching_and_grad(theta)
        err = max(abs(probs[w] - t) for w, t in targets.items())
        print("target", [round(t, 3) for t in targets.values()],
              "achieved", [round(probs[w], 4) for w in WELLS],
              "max err", f"{err:.2e}", "||theta||", round(norm(theta), 2))
    ls = Landscape(dim=12)
    targets = {3: 0.9, 4: 0.05, 5: 0.05}
    theta, _h = optimise(ls, split_loss(ls, targets), steps=300, lr=0.5)
    probs, _u, _g = ls.branching_and_grad(theta)
    print("same 90/5/5 split with momentum lr=0.5: achieved",
          [round(probs[w], 4) for w in WELLS],
          "||theta||", round(norm(theta), 2), "(overshoot)")


def table4_ensemble_reuse():
    print("\n== 4. Reusing one trajectory ensemble across parameter shifts ==")
    ls = Landscape(dim=6)
    paths = ls.sample_paths([0.0] * 6, 4000, seed=1)
    probs0 = ls.transition_probs([0.0] * 6)
    direction, _h = optimise(ls, target_loss(ls, 3), steps=50, lr=0.3)
    direction = [t / norm(direction) for t in direction]
    for scale in (0.2, 0.5, 1.0, 1.5, 2.0):
        theta = [scale * t for t in direction]
        probs1 = ls.transition_probs(theta)
        ws = [math.exp(ls.log_path_prob(p, theta, probs1)
                       - ls.log_path_prob(p, [0.0] * 6, probs0))
              for p, _e in paths]
        ess = sum(ws) ** 2 / sum(w * w for w in ws)
        est = sum(w for w, (_p, e) in zip(ws, paths) if e == 3) / sum(ws)
        true, _u, grads = ls.branching_and_grad(theta)
        # reweighted gradient estimate from the same ensemble
        gest = [0.0] * 6
        for w, (p, e) in zip(ws, paths):
            if e == 3:
                sc = ls.score_float(p, theta, probs1)
                for j in range(6):
                    gest[j] += w * sc[j]
        gest = [g / sum(ws) for g in gest]
        cos = (sum(a * b for a, b in zip(gest, grads[3]))
               / (norm(gest) * norm(grads[3]) + 1e-18))
        print(f"shift {scale:.1f}: ESS {ess:7.0f}/4000  P3 est {est:.4f} "
              f"true {true[3]:.4f}  grad cos {cos:.3f}")


def table5_rare_event():
    print("\n== 5. Rare target well: direct vs biased-ensemble reweighting ==")
    edges = list(BASE_EDGES)
    edges[4] = (1, 3, Fraction(1, 200))
    ls = Landscape(dim=6, edges=edges)
    p0, _u, g0 = ls.branching_and_grad([0.0] * 6)
    print("baseline P(well3) =", round(p0[3], 6),
          " exact |grad| =", round(norm(g0[3]), 6))
    for n in (1000, 10000, 100000):
        paths = ls.sample_paths([0.0] * 6, n, seed=3)
        probs0 = ls.transition_probs([0.0] * 6)
        hits = sum(1 for _p, e in paths if e == 3)
        gest = [0.0] * 6
        for p, e in paths:
            if e == 3:
                sc = ls.score_float(p, [0.0] * 6, probs0)
                for j in range(6):
                    gest[j] += sc[j] / n
        cos = (sum(a * b for a, b in zip(gest, g0[3]))
               / (norm(gest) * norm(g0[3]) + 1e-18))
        print(f"direct N={n}: hits {hits}, grad-est cos vs exact {cos:.3f}")
    direction, _h = optimise(ls, target_loss(ls, 3), steps=50, lr=0.3)
    direction = [t / norm(direction) for t in direction]
    n, reps = 2000, 60
    direct = []
    for rep in range(reps):
        paths = ls.sample_paths([0.0] * 6, n, seed=rep)
        direct.append(sum(1 for _p, e in paths if e == 3) / n)
    print(f"direct estimator sd (N={n}, {reps} reps):",
          round(statistics.pstdev(direct), 6))
    probs0 = ls.transition_probs([0.0] * 6)
    for scale in (0.5, 1.0, 1.5, 2.0, 3.0):
        theta = [scale * t for t in direction]
        probs_b = ls.transition_probs(theta)
        p_bias = ls.branching_and_grad(theta)[0][3]
        ests, esss = [], []
        for rep in range(reps):
            paths = ls.sample_paths(theta, n, seed=10000 + rep)
            ws = [math.exp(ls.log_path_prob(p, [0.0] * 6, probs0)
                           - ls.log_path_prob(p, theta, probs_b))
                  for p, _e in paths]
            ests.append(sum(w for w, (_p, e) in zip(ws, paths) if e == 3) / n)
            esss.append(sum(ws) ** 2 / sum(w * w for w in ws))
        print(f"bias shift {scale:.1f} (P_bias {p_bias:.3f}): "
              f"reweighted sd {statistics.pstdev(ests):.6f}, "
              f"median ESS {statistics.median(esss):.0f}/{n}")


def table6_rugged():
    print("\n== 6. Rugged landscapes: random base weights, multi-start ==")
    rng = random.Random(11)
    for dim in (6, 40):
        finals = []
        for trial in range(20):
            edges = [(s, d, Fraction(rng.randint(1, 20), rng.randint(1, 20)))
                     for s, d, _b in BASE_EDGES]
            ls = Landscape(dim=dim, seed=100 + trial, edges=edges)
            theta, _h = optimise(ls, target_loss(ls, 3), steps=150, lr=0.3)
            finals.append(ls.branching_and_grad(theta)[0][3])
        succ = sum(1 for p in finals if p >= 0.98)
        print(f"dim {dim}: reached >=98% in {succ}/20 rugged landscapes, "
              f"min {min(finals):.4f}, median {statistics.median(finals):.4f}")


def table7_mfpt():
    print("\n== 7. Designing first-passage time, and its trade-off ==")
    ls = Landscape(dim=12)
    m0, _g = ls.mfpt_and_grad([0.0] * 12)
    print("baseline MFPT", round(m0, 4))
    for budget in (0.5, 1.0, 2.0):
        fast = optimise_budget(ls, lambda th: (ls.mfpt_and_grad(th)[0],
                                               ls.mfpt_and_grad(th)[1]),
                               budget)
        slow = optimise_budget(ls, lambda th: (-ls.mfpt_and_grad(th)[0],
                                               [-x for x in
                                                ls.mfpt_and_grad(th)[1]]),
                               budget)
        print(f"budget {budget}: fastest MFPT "
              f"{ls.mfpt_and_grad(fast)[0]:.3f}, slowest "
              f"{ls.mfpt_and_grad(slow)[0]:.3f}")
    for lam in (0.0, 0.1, 0.5, 2.0):
        def loss(th, lam=lam):
            probs, _u, grads = ls.branching_and_grad(th)
            m, gm = ls.mfpt_and_grad(th)
            p = max(probs[3], 1e-12)
            return (-math.log(p) + lam * m,
                    [-g / p + lam * x for g, x in zip(grads[3], gm)])
        theta, _h = optimise(ls, loss, steps=200, lr=0.3)
        probs, _u, _g = ls.branching_and_grad(theta)
        print(f"steer to well3 with MFPT penalty {lam}: P3 {probs[3]:.4f}, "
              f"MFPT {ls.mfpt_and_grad(theta)[0]:.3f}, "
              f"||theta|| {norm(theta):.2f}")


def jacobi_eigenvalues(a):
    a = [row[:] for row in a]
    n = len(a)
    for _ in range(100):
        off = max((abs(a[i][j]), i, j) for i in range(n)
                  for j in range(n) if i != j)
        if off[0] < 1e-14:
            break
        _v, p, q = off
        theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(theta), math.sin(theta)
        for k in range(n):
            akp, akq = a[k][p], a[k][q]
            a[k][p] = c * akp - s * akq
            a[k][q] = s * akp + c * akq
        for k in range(n):
            apk, aqk = a[p][k], a[q][k]
            a[p][k] = c * apk - s * aqk
            a[q][k] = s * apk + c * aqk
    return sorted((a[i][i] for i in range(n)), reverse=True)


def table8_identifiability():
    print("\n== 8. Identifiability: 40 parameters, 2 branching degrees ==")
    ls = Landscape(dim=40)
    _p, _u, grads = ls.branching_and_grad([0.0] * 40)
    jac = [grads[w] for w in WELLS]
    gram = [[sum(jac[i][j] * jac[k][j] for j in range(40))
             for k in range(3)] for i in range(3)]
    eigs = jacobi_eigenvalues(gram)
    print("Jacobian (3 wells x 40 params) Gram eigenvalues:",
          [round(e, 6) for e in eigs], "-> rank 2, nullity 38")
    rng = random.Random(4)
    base, _u2, _g = ls.branching_and_grad([0.0] * 40)
    for scale in (0.5, 1.0):
        shifts = []
        for _trial in range(50):
            theta = [rng.gauss(0, 1) for _ in range(40)]
            theta = [scale * t / norm(theta) for t in theta]
            probs, _u3, _g3 = ls.branching_and_grad(theta)
            shifts.append(max(abs(probs[w] - base[w]) for w in WELLS))
        print(f"random ||theta||={scale} perturbations: median max "
              f"branching shift {statistics.median(shifts):.4f}")
    direction = [g / norm(grads[3]) for g in grads[3]]
    for scale in (0.5, 1.0):
        theta = [scale * t for t in direction]
        probs, _u4, _g4 = ls.branching_and_grad(theta)
        print(f"gradient-direction ||theta||={scale}: P3 {probs[3]:.4f} "
              f"(baseline {base[3]:.4f})")


if __name__ == "__main__":
    table1_gradient_exactness()
    table2_steering_budget()
    table3_splits()
    table4_ensemble_reuse()
    table5_rare_event()
    table6_rugged()
    table7_mfpt()
    table8_identifiability()
