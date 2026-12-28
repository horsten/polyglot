"""Reviewer scratch: exact discrete linear-Gaussian computation of three statistics measured in outputs/01:
  c1 = corr(D1L, D2L)          disjoint live increments
  c2 = corr(g1, D2L)           live-EMA shell at t1 vs next live increment
  c3 = corr(g2, E2 - E1)       overlapping filter-lag statistic
under two restoring-force models, to test whether a single kappa explains all three observed numbers.
  Model OU-fixed : W_{t+1} = (1-k) W_t + eps     (pull toward fixed anchor / WD-like)
  Model OU-EMA   : W_{t+1} = W_t - k (W_t - E_t) + eps   (pull toward moving EMA, Moving-Belay-like)
EMA: E_{t+1} = b E_t + (1-b) W_{t+1}.  Stationary covariance of state x=(W,E) per coordinate.
For OU-EMA, W itself is non-stationary (random walk of the pair's centroid); we use the stationary
covariance of increments by simulating a long burn-in analytically via Lyapunov iteration on (g=W-E) and
direct propagation for increments.
"""
import numpy as np

b = 0.998786
T = 2000


def stats_fixed(k):
    A = np.array([[1 - k, 0.0], [(1 - b) * (1 - k), b]])
    Bv = np.array([1.0, 1 - b])
    Q = np.outer(Bv, Bv)
    # stationary covariance by doubling
    S = np.zeros((2, 2)); Ak = A.copy(); Qk = Q.copy()
    for _ in range(60):
        S = S + Qk if _ == 0 else S
        break
    # solve discrete Lyapunov S = A S A^T + Q via vectorization
    n = 2
    M = np.eye(n * n) - np.kron(A, A)
    S = np.linalg.solve(M, Q.reshape(-1)).reshape(n, n)
    AT = np.linalg.matrix_power(A, T)
    # process noise accumulated over T steps
    QT = np.linalg.solve(np.eye(4) - np.kron(A, A), (Q - AT @ Q @ AT.T).reshape(-1)).reshape(2, 2)
    # states x0, x1 = AT x0 + n1, x2 = AT x1 + n2  (n1, n2 independent, cov QT)
    C01 = S @ AT.T            # Cov(x0, x1)
    C11 = S
    C12 = S @ AT.T            # Cov(x1, x2)
    C02 = S @ AT.T @ AT.T     # Cov(x0, x2)
    w = np.array([1.0, 0.0]); e = np.array([0.0, 1.0]); g = w - e
    # D1 = W1-W0, D2 = W2-W1
    cov_D1D2 = w @ (C12 - C11 - C02 + C01) @ w   # Cov(W1-W0, W2-W1) = C(1,2)-C(1,1)-C(0,2)+C(0,1)
    var_D = w @ (2 * S - C01 - C01.T) @ w
    c1 = cov_D1D2 / var_D
    cov_g1D2 = g @ (C12 - C11) @ w
    c2 = cov_g1D2 / np.sqrt((g @ S @ g) * var_D)
    # c3: corr(g2, E2-E1)
    cov_g2dE = g @ (S - C12.T) @ e   # Cov(g2, E2) - Cov(g2, E1); Cov(x2,x1)=C12^T
    var_dE = e @ (2 * S - C12 - C12.T) @ e
    c3 = cov_g2dE / np.sqrt((g @ S @ g) * var_dE)
    return c1, c2, c3


def stats_ema_pull(k, nsteps=3 * T, burn=40000):
    # g dynamics are stationary: work with increments via exact linear propagation of (W,E) covariance
    A = np.array([[1 - k, k], [(1 - b) * (1 - k), b + (1 - b) * k]])
    Bv = np.array([1.0, 1 - b]); Q = np.outer(Bv, Bv)
    S = np.zeros((2, 2))
    for _ in range(burn):
        S = A @ S @ A.T + Q
    # record covariances at times 0, T, 2T relative to burn-in start (state non-stationary along centroid, but
    # increments over T are stationary once g is stationary). Propagate joint covariance of (x0, xt).
    AT = np.linalg.matrix_power(A, T)
    S0 = S
    S1 = AT @ S0 @ AT.T
    # accumulate noise over T steps
    QT = np.zeros((2, 2)); P = np.eye(2)
    for _ in range(T):
        QT = A @ QT @ A.T + Q
    S1 = AT @ S0 @ AT.T + QT
    S2 = AT @ S1 @ AT.T + QT
    C01 = S0 @ AT.T; C12 = S1 @ AT.T; C02 = S0 @ AT.T @ AT.T
    w = np.array([1.0, 0.0]); e = np.array([0.0, 1.0]); g = w - e
    var_D1 = w @ (S1 - C01 - C01.T + S0) @ w
    var_D2 = w @ (S2 - C12 - C12.T + S1) @ w
    cov_D1D2 = w @ (C12 - S1 - C02 + C01) @ w
    c1 = cov_D1D2 / np.sqrt(var_D1 * var_D2)
    cov_g1D2 = g @ (C12 - S1) @ w
    c2 = cov_g1D2 / np.sqrt((g @ S1 @ g) * var_D2)
    var_dE = e @ (S2 - C12 - C12.T + S1) @ e
    cov_g2dE = g @ (S2 - C12.T) @ e
    c3 = cov_g2dE / np.sqrt((g @ S2 @ g) * var_dE)
    return c1, c2, c3


print("Observed d16 PR-84a W1: c1=-0.0606  c2=-0.0624  c3=+0.4861 ; d12 PR-87a: c1=-0.0826 c2=-0.0835 c3=+0.4561 ; embed d16: c1=+0.0117 c2=-0.0059 c3=+0.5172")
print("\nModel OU-fixed (restoring toward a FIXED anchor, e.g. WD / norm equilibrium):")
for k in [0, 1e-5, 3e-5, 6.5e-5, 1e-4, 2e-4, 3.5e-4, 5e-4]:
    c1, c2, c3 = stats_fixed(k) if k > 0 else stats_fixed(1e-9)
    print(f"  k={k:8.1e}  c1={c1:+.4f}  c2={c2:+.4f}  c3={c3:+.4f}")
print("\nModel OU-EMA (restoring toward the MOVING EMA, Moving-Belay-like):")
for k in [0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]:
    c1, c2, c3 = stats_ema_pull(k)
    print(f"  k={k:8.1e}  c1={c1:+.4f}  c2={c2:+.4f}  c3={c3:+.4f}")
