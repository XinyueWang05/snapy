"""The net-flux column solve (integration/vic-net-flux; #454 study, design A)
against its equations, written out here a second time.

One stage of snapy with the key on is compared with this file's own solution.
Its explicit increment L and explicit x1 transfers A, A_n, G_A come from a twin
block with implicit-scheme 0. The reference states the balance of each cell as
a function of (drho, dm, dp), reads the matrix off by unit vectors and solves
it densely; nothing of it is shared with the C++ solve.

  A, A_n, G_A, L   moved or added in the full step dt
  h = w2 dt        the implicit step of the stage, w2 = 1, 1/4, 2/3
  F                one net transfer per face; every gas, the heat and the
                   tangential momentum travel with it

usage: python test_vic_net_flux_solve.py
"""

import sys

import numpy as np
import snapy
import torch
from test_vic_net_flux import build, deck

RU = 8.31446261815324
MU = np.array([0.002016, 0.004002602, 0.018015])
CVR = np.array([2.5, 1.5, 3.0])
RK3 = ((0.0, 1.0, 1.0), (0.75, 0.25, 0.25), (1 / 3, 2 / 3, 2 / 3))
RULES = ("donor", "flux-recon", "recon")
G = 3  # ghost cells
T0 = 348.0


class Pair:
    """A block with the key on and its explicit twin, stepped stage by stage."""

    def __init__(self, rule="donor", n=16, nc=1, dz=500.0, g=-10.0, dx=1.0e6, u0=None, **entries):
        self.n, self.nc, self.dz, self.g, self.rule = n, nc, dz, g, rule
        cfg = deck(**{
            "integration__vic-net-flux": rule,
            "forcing__const-gravity__grav1": g,
            "geometry__cells__nx1": n,
            "geometry__cells__nx2": nc,
            "geometry__bounds": {"x1min": 0.0, "x1max": n * dz, "x2min": 0.0, "x2max": nc * dx, "x3min": 0.0, "x3max": 1.0},
        }, **entries)
        self.ng = len(cfg["species"])
        for i, off in enumerate(u0 or ()):
            cfg["species"][i]["u0_R"] = off
        self.R, self.cv = (RU / MU)[: self.ng], (CVR * RU / MU)[: self.ng]
        self.u0 = np.array(u0 or [0.0] * self.ng) * self.R
        self.open = cfg["boundary-condition"]["external"]["x1-inner"] == "custom"
        self.mesh = build(cfg)
        cfg["integration"].update({"implicit-scheme": 0, "vic-net-flux": "off"})
        cfg["dynamics"]["acoustic-filter"] = False
        self.twin = build(cfg)
        self.gas = [0] + list(range(5, 4 + self.ng))
        # the corrected potential energy's work: g dz/12 times the 3-point slope
        s = np.zeros((n, n))
        i = np.arange(1, n - 1)
        s[i, i + 1], s[i, i - 1] = 0.5, -0.5
        s[0, :3], s[-1, -3:] = (-1.5, 2, -0.5), (0.5, -2, 1.5)
        self.W = g * dz / 12 * s

    def buffer(self, mesh, name):
        return dict(mesh.blocks[0].named_buffers())[name]

    def cells(self, t):
        t = t[..., G:-G]
        return (t[..., G:-G, :] if self.nc > 1 else t).numpy().copy()[:, 0]

    def faces(self, t):
        t = t[..., G : G + self.n + 1]
        return (t[..., G:-G, :] if self.nc > 1 else t).numpy().copy()[..., 0, :, :]

    def cons(self, w):
        y = np.concatenate((1 - w[5:].sum(0, keepdims=True), w[5:]))
        r = w[0] * y
        T = w[4] / np.tensordot(self.R, r, 1)
        u = np.zeros_like(w)
        u[self.gas] = r
        u[1:4] = w[0] * w[1:4]
        u[4] = np.tensordot(self.cv, r, 1) * T + np.tensordot(self.u0, r, 1) + 0.5 * w[0] * (w[1:4] ** 2).sum(0)
        return u

    def prim(self, u):
        r = u[self.gas]
        rho = r.sum(0)
        v = u[1:4] / rho
        T = (u[4] - np.tensordot(self.u0, r, 1) - 0.5 * rho * (v**2).sum(0)) / np.tensordot(self.cv, r, 1)
        return r, rho, v, T, T * np.tensordot(self.R, r, 1)

    def load(self, mesh, u):
        r, rho, v, _, p = self.prim(u)
        w = torch.from_numpy(np.concatenate((rho[None], v, p[None], r[1:] / rho)))[:, None]
        pad = (G, G) + ((G, G) if self.nc > 1 else (0, 0))
        full = torch.nn.functional.pad(w, pad, mode="replicate")
        return mesh.initialize([{"hydro_w": full}])[0]

    def fill(self, state):
        """The driver's part with custom ends: copy the end cells outwards."""
        for key in ("hydro_u", "hydro_w") if self.open else ():
            q = state[0][key]
            q[..., :G], q[..., -G:] = q[..., G : G + 1].clone(), q[..., -G - 1 : -G].clone()

    def explicit(self, u, dt):
        """L and the transfers of the full step, offsets taken out of the energy."""
        state = self.load(self.twin, u)[0]
        # the increment itself: the end of a stage would floor the state
        du = self.twin.blocks[0].module("hydro").forward(dt, state["hydro_u"], state)
        L = self.cells(du)
        F = self.faces(self.buffer(self.twin, "hydro.F1")) * dt
        for q in (L, F):
            q[4] -= np.tensordot(self.u0, q[self.gas], 1)
        return L, F

    #### ---- the reference ---- ####

    def solve(self, u, L, F1, h, dt, wlr=None):
        """All columns; returns the increment and the net transfers."""
        X, F = L.copy(), F1.copy()
        self.info = {"reversed": 0, "zero": 0, "cut": 0, "repeats": 0}
        for c in range(self.nc):
            X[:, c], F[:, c] = self.column(u[:, c], L[:, c], F1[:, c], h, dt, None if wlr is None else wlr[:, :, c])
        return X, F

    def column(self, u, L, F1, h, dt, wlr):
        n, dz, g, R, cv, gas = self.n, self.dz, self.g, self.R, self.cv, self.gas
        cp = cv + R
        e = u.copy()
        r, rho, v, T, p = self.prim(e)
        ke = 0.5 * (v**2).sum(0)
        k = (R @ r) / (cv @ r)
        Z = rho * np.sqrt((1 + k) * p / rho)
        a, GA, At = F1[gas][:, 1:-1], F1[4][1:-1], F1[2:4][:, 1:-1]
        A = a.sum(0)
        lo, up = np.arange(n - 1), np.arange(1, n)
        y, Hc = r / rho, cp @ r / rho * T + ke
        ZL, ZR = Z[:-1], Z[1:]

        def out(q):  # what leaves each cell through its inner faces, per dz
            f = np.pad(q, [(0, 0)] * (q.ndim - 1) + [(1, 1)])
            return (f[..., 1:] - f[..., :-1]) / dz

        def mean(q):
            f = np.pad(q, (1, 1))
            return 0.5 * (f[1:] + f[:-1])

        if wlr is not None:
            fy = np.concatenate((1 - wlr[:, 5:].sum(1, keepdims=True), wlr[:, 5:]), 1)[..., 1:-1]
            f = wlr[..., 1:-1]
            fT = f[:, 4] / (f[:, 0] * np.einsum("n,sn...->s...", R, fy))
            fH = np.einsum("n,sn...->s...", cp, fy) * fT + 0.5 * (f[:, 1:4] ** 2).sum(1)

        dA = np.where(A > 0, lo, up)
        d = dA.copy()
        tried = []
        for repeat in range(1, 30):
            same = (d == dA) & (abs(A) > 1e-10 * h * (ZL + ZR))
            A0 = np.where(A == 0, 1.0, A)
            yd, Hd, vd_t = y[:, d], Hc[d], v[1:][:, d]
            if self.rule != "donor":
                side = (d == up).astype(int)
                pick = lambda q: np.where(side == 1, q[1], q[0])
                yd, Hd, vd_t = pick(fy), pick(fH), pick(f[:, 2:4])
            yf, Hf, vt = a / A0, GA / A0, At / A0
            if self.rule == "recon":
                same = same & False
            yf, Hf, vt = np.where(same, yf, yd), np.where(same, Hf, Hd), np.where(same, vt, vd_t)
            A1 = np.where(d == dA, A, A * rho[d] / rho[dA])

            def net(x):
                dr, dm, dp = x[:n], x[n : 2 * n], x[2 * n :]
                dv = (dm - v[0] * dr) / rho
                dS = (ZL * dv[:-1] + ZR * dv[1:] + dp[:-1] - dp[1:]) / (ZL + ZR)
                dP = (ZR * dp[:-1] + ZL * dp[1:] + ZL * ZR * (dv[:-1] - dv[1:])) / (ZL + ZR)
                F = A1 + h * rho[d] * dS + (h / dt) * A1 * dr[d] / rho[d]
                dM = h * dP + v[0][d] * (F - A1) + (h / dt) * A1 * dv[d]
                return F, dM, dv

            def balance(x):
                """The cells' new (drho, dm, dp) from the fluxes of x."""
                F, dM, dv = net(x)
                dr, dp = x[:n], x[2 * n :]
                drn = L[gas] - out(yf * F - a)
                mt = L[2:4] - out(vt * F - At)
                m = L[1] - out(dM) + h * g * dr
                # both ends, driver-filled too: a wall for the implicit change
                m[0] += h / dz * (dp[0] - Z[0] * dv[0])
                m[-1] -= h / dz * (dp[-1] + Z[-1] * dv[-1])
                E = L[4] - out(Hf * F - GA) + g * mean(F - A) + self.W @ (dr - L[gas].sum(0))
                pr = k * (E - v[0] * x[n : 2 * n] - (v[1:] * mt).sum(0) + ke * dr)
                pr = pr + T * ((R[:, None] - k * cv[:, None]) * drn).sum(0)
                return np.concatenate((L[gas].sum(0) - out(F - A), m, pr))

            size = np.concatenate((rho, Z, p))
            rhs = balance(np.zeros(3 * n))
            M = np.eye(3 * n)
            for j in range(3 * n):
                x = np.zeros(3 * n)
                x[j] = size[j]
                M[:, j] -= (balance(x) - rhs) / size
            x = np.linalg.solve(M, rhs / size) * size
            F = net(x)[0]
            new = np.where(F > 0, lo, up)
            if (new == d).all():
                break
            if any((new == t).all() for t in tried):
                break
            tried.append(d)
            d = new
        zero = abs(A) <= 1e-10 * h * (ZL + ZR)
        self.info["reversed"] += int(((d != dA) & ~zero).sum())
        self.info["zero"] += int(zero.sum())
        self.info["repeats"] = max(self.info["repeats"], repeat)

        # one factor per donor cell and gas; what stays keeps its donor's state
        Fn = yf * F
        full = np.pad(Fn, ((0, 0), (1, 1)))
        held = np.maximum(r + L[gas] + out(a), 0)
        go = (np.maximum(full[:, 1:], 0) + np.maximum(-full[:, :-1], 0)) / dz
        th = np.where(go > held, held / np.where(go > 0, go, 1), 1.0)
        self.info["cut"] += int((go > held).sum())
        dn = np.where(Fn > 0, lo, up)
        stay = (1 - np.take_along_axis(th, dn, 1)) * Fn
        Fn = Fn - stay
        Fm = F - stay.sum(0)
        Gn = Hf * F - (stay * (cp[:, None] * T[dn] + ke[dn])).sum(0)
        Mt = vt * F - (stay * v[1:][:, dn]).sum(1)

        X, N = L.copy(), F1.copy()
        X[gas] = L[gas] - out(Fn - a)
        X[1] = x[n : 2 * n] + out((stay * v[0][dn]).sum(0))
        X[2:4] = L[2:4] - out(Mt - At)
        X[4] = L[4] - out(Gn - GA) + g * mean(Fm - A) + self.W @ (X[gas] - L[gas]).sum(0)
        N[np.ix_(gas, range(1, n))] = Fn
        N[2:4, 1:-1], N[4, 1:-1] = Mt, Gn
        return X, N

    def size(self, u):
        """rho, momentum and energy scales of a state, per row."""
        _, rho, v, _, p = self.prim(u)
        s = np.ones(u.shape[0]) * rho.max()
        s[1:4] = (rho * np.sqrt(1.5 * p / rho)).max()
        s[4] = abs(u[4]).max()
        return s[:, None, None]

    def totals(self, u):
        """Mass of each gas, tangential momentum and E + P over the block."""
        z = (np.arange(self.n) + 0.5) * self.dz
        rho = u[self.gas].sum(0)
        pe = -self.g * rho * z - rho @ self.W.T
        rows = [u[i].sum() for i in self.gas] + [u[2].sum(), u[3].sum(), (u[4] + pe).sum()]
        scale = [abs(u[i]).sum() for i in self.gas] + [abs(rho).sum() * 1e3] * 2 + [abs(u[4]).sum()]
        return np.array(rows), np.array(scale)


def contact(s, wind=0.0, tangential=(0.0, 0.0), noise=0.0, seed=1, lower=0.8, upper=0.05):
    """An isothermal vapour contact in hydrostatic balance, with noise [m/s]."""
    n, nc = s.n, s.nc
    w = np.zeros((4 + s.ng, nc, n))
    if s.ng == 3:
        w[6] = upper
        w[6, :, : n // 2] = lower
        w[5] = (1 - w[6]) * 0.2595
    y = np.concatenate((1 - w[5:].sum(0, keepdims=True), w[5:]))
    Rm = np.tensordot(s.R, y, 1)
    p = 1.0e5 * np.exp(np.cumsum(s.g * s.dz / (Rm * T0), -1))
    w[4], w[0] = p, p / (Rm * T0)
    rng = np.random.default_rng(seed)
    w[1] = wind + noise * rng.standard_normal((nc, n))
    for i in (0, 1):
        w[2 + i] = tangential[i] * (1 + 0.3 * rng.standard_normal((nc, n)))
    w[0] *= 1 + 1e-5 * noise * rng.standard_normal((nc, n))
    return s.cons(w)


def filtered(s, u, X, cfl):
    """The acoustic filter's change of the increment X, periodic in x2."""
    r, rho, v, T, p = s.prim(u)
    y = r / rho
    C, Rg = np.tensordot(s.cv, y, 1), np.tensordot(s.R, y, 1)
    d = X[s.gas]
    dr, K, cpT = d.sum(0), 0.5 * (v**2).sum(0), (C + Rg) * T
    comp = T * (C / Rg * np.tensordot(s.R, d, 1) - np.tensordot(s.cv, d, 1))
    q = (X[4] - (v * X[1:4]).sum(0) + K * dr + comp) / cpT
    held = np.where(y > 0, rho + d / np.where(y > 0, y, 1), rho).min(0)
    held = np.minimum(rho, held).clip(0)
    out = np.zeros_like(X)
    strength = (1 - (0.9 / cfl) ** 2) / (1 - (0.9 / 1.8) ** 2)
    for weight, k in ((82, 1), (47, 2), (-30, 3)):
        for x in (k, -k):
            j = lambda f: np.roll(f, -x, -2)
            sign = 1.0 if weight > 0 else -1.0
            de = np.clip(sign * (j(q) - q), -held, j(held))
            f = strength * abs(weight) / 512 * de
            out[s.gas] += f * np.where(de > 0, j(y), y)
            out[1:4] += 0.5 * f * (v + j(v))
            out[4] += f * np.where(de > 0, j(cpT + K), cpT + K)
    return out


CASES = {
    # name: Pair arguments, contact arguments, dt, what the case must show
    "contact at rest": ({}, {}, 110.0, "zero"),
    "wind up": ({}, {"wind": 20.0}, 20.0, None),
    "wind down, tangential wind": ({}, {"wind": -20.0, "tangential": (30.0, -12.0)}, 20.0, None),
    "strong noise": ({"n": 24}, {"noise": 15.0, "tangential": (20.0, 10.0)}, 60.0, "reversed"),
    "no gravity": ({"g": 0.0}, {"noise": 15.0, "wind": 10.0, "tangential": (20.0, 10.0)}, 40.0, "reversed"),
    "outflow cut": ({"n": 96}, {"wind": 100.0, "upper": 0.0, "noise": 2.0, "tangential": (20.0, 10.0)}, 16.0, "cut"),
    "energy offsets": ({"u0": (0.0, 3.0, -900.0)}, {"noise": 15.0, "tangential": (20.0, 10.0)}, 60.0, "reversed"),
    "driver-filled ends": ({"boundary-condition__external__x1-inner": "custom", "boundary-condition__external__x1-outer": "custom"}, {"wind": 5.0, "noise": 2.0}, 40.0, None),
    "one gas": ({"species": None}, {"noise": 15.0, "tangential": (20.0, 10.0)}, 60.0, "reversed"),
    "three cells": ({"n": 3}, {"noise": 10.0}, 60.0, None),
}


def pair(name, rule):
    kw, start, dt, shows = CASES[name]
    kw = dict(kw)
    if "species" in kw:
        kw["species"] = [{"name": "H2", "composition": {"H": 2}, "cv_R": 2.5, "phase": "gas"}]
    s = Pair(rule, **kw)
    return s, contact(s, **start), dt, shows


def test_matches_the_equations():
    """Every rule and case, each of the three stages: 1e-11 of the state's scale."""
    for rule in RULES:
        for name in CASES:
            s, u, dt, shows = pair(name, rule)
            state = s.load(s.mesh, u)
            u = s.cells(state[0]["hydro_u"])
            seen, worst = {}, []
            for stage, (w0, w1, w2) in enumerate(RK3):
                s.fill(state)
                b = s.cells(state[0]["hydro_u"])
                L, F1 = s.explicit(b, dt)
                s.mesh.forward(state, dt, stage)
                wlr = s.faces(s.buffer(s.mesh, "hydro.icorr.net_flux_wlr")) if rule != "donor" else None
                X, N = s.solve(b, L, F1, w2 * dt, dt, wlr)
                for key, value in s.info.items():
                    seen[key] = seen.get(key, 0) + value
                X[4] += np.tensordot(s.u0, X[s.gas], 1)
                got = s.cells(state[0]["hydro_u"])
                worst.append((abs(got - (w0 * u + w1 * b + w2 * X)) / s.size(u)).max())
                # the register's total holds the one net transfer of each face
                total = s.faces(s.buffer(s.mesh, "hydro.F1")) * dt
                mass = abs(total - N)[s.gas].max() / (s.dz * s.size(u)[0].max())
                assert mass < 1e-11, (rule, name, stage, mass)
            print(f"{rule:10s} {name:27s} " + " ".join(f"{e:.1e}" for e in worst), seen)
            assert max(worst) < 1e-11, (rule, name, worst)
            assert shows is None or seen[shows] > 0, (rule, name, seen)


def test_face_states():
    """The kept face states are the Riemann solver's: where no species is cut,
    the explicit flux carries the composition of its upwind state."""
    for g in (0.0, -10.0):
        s = Pair("recon", g=g)
        u = contact(s, wind=20.0, tangential=(30.0, -12.0), noise=2.0)
        state = s.load(s.mesh, u)
        _, F1 = s.explicit(s.cells(state[0]["hydro_u"]), 1.0)
        s.mesh.forward(state, 1.0, 0)
        f = s.faces(s.buffer(s.mesh, "hydro.icorr.net_flux_wlr"))[..., 0, 1:-1]
        a = F1[s.gas][:, 0, 1:-1]
        A = a.sum(0)
        up = np.where(A > 0, f[0], f[1])
        assert abs(a[1:] / A - up[5:]).max() < 1e-12
        assert abs(F1[2:4, 0, 1:-1] / A - up[2:4]).max() < 1e-9


def test_closed_column():
    """Mass of each gas, tangential momentum and E + P over 20 steps, with a
    limited outflow in the run; no gas falls below zero."""
    for rule in RULES:
        for nc, filt in ((1, False), (8, True)):
            kw = {"dynamics__acoustic-filter": True, "integration__cfl": 1.2} if filt else {}
            s = Pair(rule, n=96, nc=nc, **kw)  # the ends do not stop the middle at once
            u = contact(s, wind=100.0, noise=2.0, upper=0.0, tangential=(20.0, 10.0))
            state = s.load(s.mesh, u)
            before, scale = s.totals(s.cells(state[0]["hydro_u"]))
            low, cut = 0.0, 0.0
            for _ in range(20):
                s.mesh.set_cycle(1)
                for stage in range(3):
                    s.mesh.forward(state, 16.0, stage)
                    now = s.cells(state[0]["hydro_u"])
                    low = min(low, (now[s.gas] / now[s.gas].sum(0)).min())
                cut += float(s.buffer(s.mesh, "hydro.icorr.net_flux_stats")[2])
            drift = abs(s.totals(now)[0] - before) / scale
            print(f"{rule:10s} columns {nc} drift {drift.max():.1e} lowest {low:.1e} cut {cut:.0f}")
            assert np.isfinite(now).all() and drift.max() < 1e-13, (rule, nc, drift)
            assert low > -1e-14 and cut > 0, (rule, nc, low, cut)


def test_one_transfer_per_face():
    """Without the filter and with it, the gases of a face move one way and the
    kept total is the sum of the posts."""
    for filt in (False, True):
        kw = {"dynamics__acoustic-filter": True, "integration__cfl": 1.2} if filt else {}
        s = Pair("donor", n=24, nc=8, **kw)
        state = s.load(s.mesh, contact(s, noise=15.0))
        _, F1 = s.explicit(s.cells(state[0]["hydro_u"]), 60.0)
        s.mesh.forward(state, 60.0, 0)
        F = s.faces(s.buffer(s.mesh, "hydro.F1"))[s.gas] * 60.0
        size = max(abs(F).max(), abs(F1[s.gas]).max())
        both = np.minimum(F.max(0), -F.min(0)).max()  # an opposing pair
        assert both < 1e-13 * size, (filt, both, size)
        kept = [b for k, b in s.mesh.blocks[0].named_buffers() if "vic" in k and "mass_total" in k]
        assert len(kept) == 1
        total = s.faces(kept[0])[0] * 60.0
        gap = abs(F.sum(0) - F1[s.gas].sum(0) - total).max()
        assert gap < 1e-13 * size, (filt, gap, size)
        if filt:
            assert abs(total).max() > 0


def test_second_solve():
    """With the filter on the solve is repeated with the filtered increment and
    replaces the first one: X = solve(L + filter(solve(L)))."""
    for rule in RULES:
        s = Pair(rule, n=16, nc=8, **{"dynamics__acoustic-filter": True, "integration__cfl": 1.2})
        state = s.load(s.mesh, contact(s, noise=10.0, tangential=(20.0, 10.0)))
        u = s.cells(state[0]["hydro_u"])
        errs, size = [], 0.0
        for stage, (w0, w1, w2) in enumerate(RK3):
            b = s.cells(state[0]["hydro_u"])
            L, F1 = s.explicit(b, 60.0)
            s.mesh.forward(state, 60.0, stage)
            wlr = s.faces(s.buffer(s.mesh, "hydro.icorr.net_flux_wlr")) if rule != "donor" else None
            first, _ = s.solve(b, L, F1, w2 * 60.0, 60.0, wlr)
            change = filtered(s, b, first, 1.2)
            X, _ = s.solve(b, L + change, F1, w2 * 60.0, 60.0, wlr)
            got = s.cells(state[0]["hydro_u"])
            errs.append((abs(got - (w0 * u + w1 * b + w2 * X)) / s.size(u)).max())
            size = max(size, (abs(X - first) / s.size(u)).max())
        print(f"{rule:10s} second solve {max(errs):.1e} of a change {size:.1e}")
        assert max(errs) < 1e-11 and size > 1e-6, (rule, errs, size)


def test_contact_at_rest_stays():
    """A strong contact at rest, 250 s steps, 40 steps from 5e-5 m/s noise."""
    for rule in RULES:
        s = Pair(rule, n=48)
        w = s.load(s.mesh, contact(s))[0]["hydro_w"][..., G:-G].clone()
        w = snapy.balance_column(w, torch.full((s.n,), s.dz, dtype=torch.float64), -s.g)[0]
        w[1] = 5.0e-5 * torch.randn(w[1].shape, dtype=w.dtype, generator=torch.manual_seed(1))
        state = s.mesh.initialize([{"hydro_w": torch.nn.functional.pad(w[:, 0], (G, G), mode="replicate")[:, None]}])[0]
        for _ in range(40):
            s.mesh.set_cycle(1)
            for stage in range(3):
                s.mesh.forward(state, 250.0, stage)
            assert int(s.mesh.check_redo(state)) == 0
        T = s.prim(s.cells(state[0]["hydro_u"]))[3]
        print(f"{rule:10s} at rest, largest temperature change {abs(T - T0).max():.1e} K")
        assert abs(T - T0).max() < 1e-3


def test_flow_through_driver_filled_ends():
    """A uniform 4 m/s flow through the ends stays uniform at 110 s steps."""
    ends = {"boundary-condition__external__x1-inner": "custom", "boundary-condition__external__x1-outer": "custom"}
    for rule in RULES:
        s = Pair(rule, n=48, g=0.0, **ends)
        state = s.load(s.mesh, contact(s, wind=4.0, lower=0.05))
        for _ in range(20):
            s.mesh.set_cycle(1)
            for stage in range(3):
                s.fill(state)
                s.mesh.forward(state, 110.0, stage)
            assert int(s.mesh.check_redo(state)) == 0, rule
        T = s.prim(s.cells(state[0]["hydro_u"]))[3]
        assert abs(T - T0).max() < 1e-6, (rule, abs(T - T0).max())


def test_failed_column():
    """A column with a nonfinite input keeps its explicit increment and marks
    the step failed; its neighbours are solved."""
    s = Pair("donor", nc=8, **{"dynamics__equation-of-state__limiter": False})
    state = s.load(s.mesh, contact(s, noise=1.0))
    s.mesh.set_cycle(1)
    state[0]["hydro_u"][4, 0, G + 4, G + 5] = float("nan")
    s.mesh.forward(state, 1.0, 0)
    u = s.cells(state[0]["hydro_u"])
    assert np.isnan(u[:, 4]).any() and np.isfinite(u[:, 0]).all()
    assert int(s.mesh.check_redo(state)) != 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    failed = []
    for name, test in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            try:
                test()
                print("PASS", name, flush=True)
            except Exception as err:
                failed.append(name)
                print("FAIL", name, type(err).__name__, str(err).split("\n")[0][:400], flush=True)
    if failed:
        sys.exit("failed: " + ", ".join(failed))
    print("OK")
