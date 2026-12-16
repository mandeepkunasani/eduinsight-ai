"""Discrete (categorical) Hidden Markov Model implemented from scratch with NumPy (Unit 4).

Notation
--------
N  hidden states, M observation symbols (Low=0, Medium=1, High=2), T sequence length.
pi  (N,)     initial state distribution         pi_i = P(z_1 = i)
A   (N, N)   transition matrix                  A_ij = P(z_{t+1} = j | z_t = i)
B   (N, M)   emission matrix                    B_ik = P(o_t = k | z_t = i)

Algorithms
----------
forward   – scaled alpha recursion; log P(O | model) = sum_t log c_t
backward  – scaled beta recursion using the same scaling constants c_t
posteriors – gamma_t(i) = P(z_t=i | O) and xi_t(i,j) = P(z_t=i, z_{t+1}=j | O)
baum_welch – EM: E-step = forward-backward, M-step = re-estimate pi, A, B
viterbi   – most likely state path, computed in log space

All routines are vectorised over a batch of equal-length sequences O with shape (S, T).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

SYMBOLS = ["Low", "Medium", "High"]
EPS = 1e-12


@dataclass
class HMMParams:
    pi: np.ndarray
    A: np.ndarray
    B: np.ndarray

    @property
    def n_states(self) -> int:
        return len(self.pi)

    def to_dict(self) -> dict:
        return {"pi": self.pi.tolist(), "A": self.A.tolist(), "B": self.B.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "HMMParams":
        return cls(np.asarray(d["pi"], float), np.asarray(d["A"], float), np.asarray(d["B"], float))


# --------------------------------------------------------------------------- forward / backward
def forward(params: HMMParams, O: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scaled forward algorithm.

    Returns
    -------
    alpha_hat : (S, T, N) normalised forward variables, alpha_hat[s,t,:] sums to 1
    c         : (S, T) scaling constants, c_t = P(o_t | o_1..o_{t-1})
    loglik    : (S,) log P(O_s | model) = sum_t log c_t
    """
    O = np.atleast_2d(O)
    S, T = O.shape
    N = params.n_states
    alpha = np.zeros((S, T, N))
    c = np.zeros((S, T))
    a = params.pi[None, :] * params.B[:, O[:, 0]].T            # (S, N)
    c[:, 0] = a.sum(axis=1)
    alpha[:, 0] = a / np.maximum(c[:, 0:1], EPS)
    for t in range(1, T):
        a = (alpha[:, t - 1] @ params.A) * params.B[:, O[:, t]].T
        c[:, t] = a.sum(axis=1)
        alpha[:, t] = a / np.maximum(c[:, t:t + 1], EPS)
    loglik = np.log(np.maximum(c, EPS)).sum(axis=1)
    return alpha, c, loglik


def backward(params: HMMParams, O: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Scaled backward algorithm using the forward scaling constants. Returns beta_hat (S, T, N)."""
    O = np.atleast_2d(O)
    S, T = O.shape
    N = params.n_states
    beta = np.zeros((S, T, N))
    beta[:, T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        b = (params.B[:, O[:, t + 1]].T * beta[:, t + 1]) @ params.A.T
        beta[:, t] = b / np.maximum(c[:, t + 1:t + 2], EPS)
    return beta


def posteriors(params: HMMParams, O: np.ndarray):
    """Forward-backward posteriors. Returns gamma (S,T,N), xi (S,T-1,N,N), loglik (S,), alpha, beta, c."""
    O = np.atleast_2d(O)
    alpha, c, loglik = forward(params, O)
    beta = backward(params, O, c)
    gamma = alpha * beta
    gamma /= np.maximum(gamma.sum(axis=2, keepdims=True), EPS)
    # xi_t(i,j) = alpha_t(i) A_ij B_j(o_{t+1}) beta_{t+1}(j) / c_{t+1}
    emis_next = params.B[:, O[:, 1:]].transpose(1, 2, 0)        # (S, T-1, N)
    xi = (alpha[:, :-1, :, None] * params.A[None, None, :, :]
          * (emis_next * beta[:, 1:])[:, :, None, :]) / np.maximum(c[:, 1:, None, None], EPS)
    xi /= np.maximum(xi.sum(axis=(2, 3), keepdims=True), EPS)
    return gamma, xi, loglik, alpha, beta, c


# --------------------------------------------------------------------------- Viterbi
def viterbi(params: HMMParams, O: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Most likely hidden-state path for each sequence. Returns (paths (S,T), log-prob of best path (S,))."""
    O = np.atleast_2d(O)
    S, T = O.shape
    N = params.n_states
    logA = np.log(np.maximum(params.A, EPS))
    logB = np.log(np.maximum(params.B, EPS))
    delta = np.log(np.maximum(params.pi, EPS))[None, :] + logB[:, O[:, 0]].T   # (S, N)
    psi = np.zeros((S, T, N), dtype=int)
    for t in range(1, T):
        scores = delta[:, :, None] + logA[None, :, :]                        # (S, from, to)
        psi[:, t] = scores.argmax(axis=1)
        delta = scores.max(axis=1) + logB[:, O[:, t]].T
    paths = np.zeros((S, T), dtype=int)
    paths[:, T - 1] = delta.argmax(axis=1)
    best = delta.max(axis=1)
    for t in range(T - 2, -1, -1):
        paths[:, t] = psi[np.arange(S), t + 1, paths[:, t + 1]]
    return paths, best


# --------------------------------------------------------------------------- Baum-Welch
@dataclass
class FitResult:
    params: HMMParams
    log_likelihood: float
    history: list[float]
    n_iter: int
    converged: bool
    restarts: list[dict] = field(default_factory=list)


def _random_params(N: int, M: int, rng: np.random.Generator) -> HMMParams:
    pi = rng.dirichlet(np.ones(N))
    A = rng.dirichlet(np.ones(N), size=N)
    B = rng.dirichlet(np.ones(M), size=N)
    return HMMParams(pi, A, B)


def baum_welch_single(O: np.ndarray, init: HMMParams, M: int, max_iter: int, tol: float):
    """One EM run from a given initialisation. Convergence: improvement in mean per-sequence LL < tol."""
    params = HMMParams(init.pi.copy(), init.A.copy(), init.B.copy())
    S = O.shape[0]
    history: list[float] = []
    converged = False
    onehot = np.eye(M)[O]                                          # (S, T, M)
    for it in range(max_iter):
        gamma, xi, loglik, *_ = posteriors(params, O)              # E-step
        total = float(loglik.sum())
        history.append(total)
        if it > 0 and (history[-1] - history[-2]) / S < tol:
            converged = True
            break
        # M-step
        pi = gamma[:, 0].mean(axis=0)
        A = xi.sum(axis=(0, 1)) / np.maximum(gamma[:, :-1].sum(axis=(0, 1))[:, None], EPS)
        B = np.einsum("stn,stm->nm", gamma, onehot) / np.maximum(gamma.sum(axis=(0, 1))[:, None], EPS)
        # keep strictly positive & row-stochastic for numerical safety
        A = np.maximum(A, 1e-10); A /= A.sum(axis=1, keepdims=True)
        B = np.maximum(B, 1e-10); B /= B.sum(axis=1, keepdims=True)
        pi = np.maximum(pi, 1e-10); pi /= pi.sum()
        params = HMMParams(pi, A, B)
    if not converged:  # score final parameters
        history.append(float(forward(params, O)[2].sum()))
    return params, history, converged


def fit_hmm(O: np.ndarray, n_states: int, n_symbols: int = 3, max_iter: int = 200, tol: float = 1e-4,
            n_restarts: int = 5, random_state: int = 42,
            progress: Callable[[int, str], None] | None = None) -> FitResult:
    rng = np.random.default_rng(random_state)
    best: FitResult | None = None
    restarts = []
    for r in range(n_restarts):
        if progress:
            progress(10 + int(60 * r / n_restarts), f"Baum-Welch restart {r + 1}/{n_restarts}")
        init = _random_params(n_states, n_symbols, rng)
        params, hist, conv = baum_welch_single(O, init, n_symbols, max_iter, tol)
        ll = hist[-1]
        restarts.append({"restart": r + 1, "log_likelihood": ll, "iterations": len(hist) - 1, "converged": conv})
        if best is None or ll > best.log_likelihood:
            best = FitResult(params, ll, hist, len(hist) - 1, conv)
    best.restarts = restarts
    return best


def order_states(params: HMMParams) -> tuple[HMMParams, list[int]]:
    """Relabel states by expected emission (sum_k k * B_ik) so state 0 is the lowest-performing state."""
    expected = params.B @ np.arange(params.B.shape[1])
    order = list(np.argsort(expected))
    return HMMParams(params.pi[order], params.A[np.ix_(order, order)], params.B[order]), [int(i) for i in order]


def state_names(params: HMMParams) -> list[str]:
    n = params.n_states
    expected = params.B @ np.arange(params.B.shape[1])
    if n == 2:
        base = ["Lower-performance state", "Higher-performance state"]
    elif n == 3:
        base = ["Lower-performance state", "Middle state", "Higher-performance state"]
    else:
        base = [f"State {i} (rank {i + 1} of {n})" for i in range(n)]
    return [f"{b} · E[level]={e:.2f}" for b, e in zip(base, expected)]


# --------------------------------------------------------------------------- baselines
def iid_baseline(train: np.ndarray, test: np.ndarray, M: int = 3, alpha: float = 1.0) -> dict:
    """Each observation drawn independently from one categorical distribution (Laplace-smoothed)."""
    counts = np.bincount(train.ravel(), minlength=M) + alpha
    p = counts / counts.sum()
    ll = np.log(p)[test].sum(axis=1)
    return {"probabilities": p.tolist(), "loglik": ll, "n_params": M - 1}


def markov_baseline(train: np.ndarray, test: np.ndarray, M: int = 3, alpha: float = 1.0) -> dict:
    """First-order Markov chain on the *observed* symbols (no hidden layer)."""
    init = np.bincount(train[:, 0], minlength=M) + alpha
    init = init / init.sum()
    trans = np.full((M, M), alpha)
    np.add.at(trans, (train[:, :-1].ravel(), train[:, 1:].ravel()), 1)
    trans = trans / trans.sum(axis=1, keepdims=True)
    ll = np.log(init)[test[:, 0]] + np.log(trans[test[:, :-1], test[:, 1:]]).sum(axis=1)
    return {"initial": init.tolist(), "transition": trans.tolist(), "loglik": ll, "n_params": (M - 1) + M * (M - 1)}


def hmm_param_count(N: int, M: int = 3) -> int:
    return (N - 1) + N * (N - 1) + N * (M - 1)


# --------------------------------------------------------------------------- discretisation
def tertile_cutpoints(values: np.ndarray) -> np.ndarray:
    """Per-column 33.3% and 66.7% quantiles. values: (n, T) -> (T, 2)."""
    return np.quantile(values, [1 / 3, 2 / 3], axis=0).T


def discretise(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Low (<= q1/3) = 0, Medium (<= q2/3) = 1, High (> q2/3) = 2, column by column."""
    out = np.zeros(values.shape, dtype=int)
    for t in range(values.shape[1]):
        out[:, t] = np.where(values[:, t] <= cuts[t, 0], 0, np.where(values[:, t] <= cuts[t, 1], 1, 2))
    return out
