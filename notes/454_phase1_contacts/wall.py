"""AGREED by Sihe, Xinyue and Jiheng for C2, C3, C4 and C7 (plan choice O31). Not used
by run.py or check.py, and it does nothing when started.

Implicit wall term of design A's column solve, from saved states only; README.md,
"Wall term", has the formula. The formula can be wrong in a stage where the transfer
limit cuts a transfer near an end: through the first or last inner face and, with
gravity, also through the next two. The counts in stage_net_flux_stats show that a
cut happened, not where. A step is "not determined" if entry 2 or entry 3 is above 0
after the third stage of the accepted attempt; the count restarts with each attempt.
A step with a floor that is not exempt under F3 is also "not determined", even if the
count is 0. Exact only for e0 = 0, as in these decks: T and dE leave out the gases'
reference energy. Not for the key off. Column sums per unit horizontal area; one column of [variables, cells]."""
import numpy as np

RK3 = ((0.0, 1.0, 1.0), (0.75, 0.25, 0.25), (1 / 3, 2 / 3, 2 / 3))  # w0, w1, w2
RU = 8.31446261815324
MU = np.array([0.002016, 0.004002602, 0.018015])  # H2, He, H2O, kg/mol
CV_R = np.array([2.5, 1.5, 3.0])
GAS = [0, 5, 6]


def wall_term(u_in, X, h, sign_dv=1.0):
    """Impulses [Pa s] of the lower and the upper wall on the column, for one stage.
    u_in, X: [7, n], the stage's input state and its increment for the full step dt; h = w2 dt."""
    R, cv = RU / MU, CV_R * RU / MU
    out = []
    for i, side in ((0, 1.0), (-1, -1.0)):
        r, d = u_in[GAS, i], X[GAS, i]
        rho, drho = r.sum(), d.sum()
        v = u_in[1:4, i] / rho
        ke = 0.5 * (v @ v)
        T = (u_in[4, i] - rho * ke) / (cv @ r)  # energies without internal-energy offsets
        p = (R @ r) * T
        k = (R @ r) / (cv @ r)
        Z = np.sqrt((1 + k) * p * rho)
        dv = (X[1, i] - v[0] * drho) / rho
        dp = k * (X[4, i] - v @ X[1:4, i] + ke * drho) + T * ((R - k * cv) @ d)
        out.append(side * h * (dp - side * sign_dv * Z * dv))
    return np.array(out)


def step_terms(start, stage_u, stage_f1, dt, dz, g, sign_dv=1.0, h_full=False, no_w2=False):
    """start [7, n]; stage_u [3, 7, n]; stage_f1 [3, 7, n + 1]. Per stage: explicit wall impulse,
    gravity impulse, implicit wall impulses (lower, upper), for the increments of the full dt."""
    u_in, rows = start, []
    for s, (w0, w1, w2) in enumerate(RK3):
        X = stage_u[s] - w0 * start - w1 * u_in
        X = X if no_w2 else X / w2
        h = dt if h_full else w2 * dt
        rho_in, drho = u_in[GAS].sum(), X[GAS].sum()
        wall = dt * (stage_f1[s, 1, 0] - stage_f1[s, 1, -1])
        grav = g * dz * (dt * rho_in + h * drho)
        rows.append((wall, grav, *wall_term(u_in, X, h, sign_dv)))
        u_in = stage_u[s]
    return np.array(rows)


def combine(q, weights=True):
    """S <- w1 S + w2 q over the stages: 1/6, 1/6, 2/3."""
    S = 0.0 * q[0]
    for (w0, w1, w2), x in zip(RK3, q):
        S = w1 * S + w2 * x if weights else S + x
    return S
