"""Correctness checks for the from-scratch HMM against brute-force enumeration."""
import itertools

import numpy as np

from app.ml.hmm import (HMMParams, _random_params, baum_welch_single, discretise, forward, posteriors,
                        tertile_cutpoints, viterbi)


def brute_force(params: HMMParams, obs):
    N, T = params.n_states, len(obs)
    total, best_p, best_path = 0.0, -1, None
    marg = np.zeros((T, N))
    for path in itertools.product(range(N), repeat=T):
        p = params.pi[path[0]] * params.B[path[0], obs[0]]
        for t in range(1, T):
            p *= params.A[path[t - 1], path[t]] * params.B[path[t], obs[t]]
        total += p
        for t, s in enumerate(path):
            marg[t, s] += p
        if p > best_p:
            best_p, best_path = p, path
    return total, best_path, best_p, marg / total


def test_forward_backward_viterbi_match_brute_force():
    rng = np.random.default_rng(0)
    for N in (2, 3):
        params = _random_params(N, 3, rng)
        O = rng.integers(0, 3, size=(20, 6))
        _, _, ll = forward(params, O)
        gamma, xi, ll2, *_ = posteriors(params, O)
        paths, best = viterbi(params, O)
        for s in range(len(O)):
            total, bpath, bp, marg = brute_force(params, O[s])
            assert np.isclose(ll[s], np.log(total))
            assert np.isclose(ll2[s], np.log(total))
            assert np.allclose(gamma[s], marg, atol=1e-9)
            assert np.isclose(best[s], np.log(bp))
            assert tuple(paths[s]) == bpath
            # xi marginalises to gamma
            assert np.allclose(xi[s].sum(axis=2), gamma[s, :-1], atol=1e-9)


def test_baum_welch_monotonic_and_recovers_structure():
    rng = np.random.default_rng(1)
    true = HMMParams(np.array([0.6, 0.4]), np.array([[0.9, 0.1], [0.2, 0.8]]),
                     np.array([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]]))
    S, T = 3000, 6
    O = np.zeros((S, T), dtype=int)
    z = rng.choice(2, size=S, p=true.pi)
    for t in range(T):
        if t:
            z = np.array([rng.choice(2, p=true.A[k]) for k in z])
        O[:, t] = [rng.choice(3, p=true.B[k]) for k in z]
    params, hist, conv = baum_welch_single(O, _random_params(2, 3, rng), 3, 300, 1e-6)
    diffs = np.diff(hist)
    assert (diffs > -1e-6).all(), "EM log-likelihood must be non-decreasing"
    true_ll = forward(true, O)[2].sum()
    assert hist[-1] >= true_ll - 5  # fitted model is at least as good as the generator (up to noise)


def test_tertiles():
    v = np.arange(1, 10, dtype=float)[:, None]
    cuts = tertile_cutpoints(v)
    d = discretise(v, cuts)
    assert np.bincount(d.ravel()).tolist() == [3, 3, 3]
