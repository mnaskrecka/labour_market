import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="DMP: Productivity shock", layout="centered")
st.title("DMP model: productivity shock and unemployment dynamics")

st.sidebar.header("Parameters")

r     = st.sidebar.slider("Discount rate r", 0.00, 0.20, 0.04, 0.005)
s     = st.sidebar.slider("Separation rate s", 0.00, 0.20, 0.03, 0.005)
kappa = st.sidebar.slider("Matching efficiency kappa", 0.05, 2.00, 0.60, 0.05)
alpha = st.sidebar.slider("Matching elasticity alpha", 0.05, 0.95, 0.50, 0.05)

b   = st.sidebar.slider("Unemployment payoff b", 0.00, 2.00, 0.40, 0.05)
c   = st.sidebar.slider("Vacancy cost c", 0.01, 2.00, 0.20, 0.01)
phi = st.sidebar.slider("Bargaining power phi", 0.05, 0.95, 0.50, 0.05)

p0 = st.sidebar.slider("Baseline productivity p0", 0.10, 5.00, 1.00, 0.05)
dp = st.sidebar.slider("Permanent shock Delta_p", 0.00, 5.00, 0.20, 0.05)
p1 = p0 + dp

T = st.sidebar.slider("Time horizon T", 10, 300, 120, 10)
n_points = st.sidebar.slider("Grid points", 200, 5000, 1200, 200)

def q(theta):
    return kappa * theta**(-alpha)

def f(theta):
    return kappa * theta**(1 - alpha)

def J(theta, p):
    return ((1 - phi) * (p - b) - phi * c * theta) / (r + s)

def theta_star(p, tol=1e-10, max_iter=250):
    def F(theta):
        return c / q(theta) - J(theta, p)

    if p <= b:
        return None

    lo = 1e-8
    hi = 1.0
    flo = F(lo)

    for _ in range(80):
        fhi = F(hi)
        if flo * fhi <= 0:
            break
        hi *= 2.0
    else:
        return None

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fmid = F(mid)
        if flo * fmid <= 0:
            hi = mid
        else:
            lo = mid
            flo = fmid
        if abs(hi - lo) < tol:
            break

    return 0.5 * (lo + hi)

theta0 = theta_star(p0)
theta1 = theta_star(p1)

if theta0 is None or theta1 is None:
    st.error("No equilibrium theta* found. Try higher p0, lower b/c, or adjust kappa, alpha, phi.")
    st.stop()

f0 = f(theta0)
f1 = f(theta1)
u0_star = s / (s + f0)
u1_star = s / (s + f1)

c1, c2, c3 = st.columns(3)
c1.metric("theta* (baseline)", f"{theta0:.3f}")
c2.metric("theta* (after shock)", f"{theta1:.3f}", delta=f"{theta1-theta0:+.3f}")
c3.metric("u* (baseline -> new)", f"{u0_star:.3f} -> {u1_star:.3f}", delta=f"{u1_star-u0_star:+.3f}")

theta_max = max(6.0, 1.5 * theta1)
theta_grid = np.linspace(0.01, theta_max, 500)

lhs  = c / q(theta_grid)
rhs0 = J(theta_grid, p0)
rhs1 = J(theta_grid, p1)

fig1, ax1 = plt.subplots(figsize=(7,4))
ax1.plot(theta_grid, lhs,  label=r"$c/q(\theta)$")
ax1.plot(theta_grid, rhs0, label=rf"$J(\theta)$ (p={p0:.2f})")
ax1.plot(theta_grid, rhs1, linestyle="--", label=rf"$J(\theta)$ (p={p1:.2f})")
ax1.axvline(theta0, linestyle=":", linewidth=1)
ax1.axvline(theta1, linestyle=":", linewidth=1)
ax1.scatter([theta0, theta1], [c/q(theta0), c/q(theta1)], zorder=5)
ax1.set_xlabel(r"Tightness $\theta$")
ax1.set_ylabel("Value")
ax1.set_title("Job creation condition and productivity shock")
ax1.grid(True)
ax1.legend()
st.pyplot(fig1)

t = np.linspace(0.0, T, n_points)
u = u1_star + (u0_star - u1_star) * np.exp(-(s + f1) * t)

fig2, ax2 = plt.subplots(figsize=(7,4))
ax2.plot(t, u, label=r"$u(t)$")
ax2.axhline(u0_star, color="gray", linestyle="--", label=rf"old $u^*={u0_star:.3f}$")
ax2.axhline(u1_star, color="black", linestyle="--", label=rf"new $u^*={u1_star:.3f}$")
ax2.set_xlabel("time")
ax2.set_ylabel(r"unemployment rate $u(t)$")
ax2.set_title("Unemployment transition after the shock")
ax2.grid(True)
ax2.legend()
st.pyplot(fig2)

st.markdown(r"""
### Interpretation
A permanent productivity increase raises the value of a filled job and increases equilibrium tightness $\theta^*$.
Higher tightness increases the job-finding rate $f(\theta)$ and lowers steady-state unemployment
$u^* = \frac{s}{s+f(\theta^*)}$.

Unemployment cannot jump on impact, but it immediately starts falling and converges monotonically to the new, lower steady state.
The speed of convergence is governed by $s+f(\theta^*)$.
""")
