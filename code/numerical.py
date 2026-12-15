from pathlib import Path
import sys
import math
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

Vs = 10.0
R = 1000.0
C = 1000e-6
V0 = 0.0
t_end = 5.0

tau = R * C

sizes = [0.2, 0.1, 0.05, 0.025]


def f(t, vc):
    return (Vs - vc) / tau


def solve(h):

    n = round(t_end / h)

    assert math.isclose(n * h, t_end)

    t = np.linspace(0, t_end, n + 1)

    euler = np.full(n + 1, V0, dtype=float)
    rk4 = euler.copy()

    for i in range(n):

        # Explicit Euler method
        euler[i + 1] = (
            euler[i] + h * f(t[i], euler[i])
        )

        # Fourth-order Runge-Kutta method
        v = rk4[i]

        k1 = f(t[i], v)

        k2 = f(
            t[i] + h / 2,
            v + h * k1 / 2
        )

        k3 = f(
            t[i] + h / 2,
            v + h * k2 / 2
        )

        k4 = f(
            t[i] + h,
            v + h * k3
        )

        rk4[i + 1] = (
            v + h * (k1 + 2*k2 + 2*k3 + k4) / 6
        )

    exact = Vs + (V0 - Vs) * np.exp(-t / tau)

    return t, euler, rk4, exact


def main():

    print("=== RC CHARGING CIRCUIT ===")

    print(
        f"RC charging: Vs={Vs:g} V, "
        f"R={R:g} ohm, C={C:g} F, "
        f"V0={V0:g} V, tau={tau:g} s, "
        f"final time={t_end:g} s"
    )

    print("\n=== NUMERICAL RESULTS ===")

    print(
        "h(s) steps Euler(V) Euler error(V) "
        "RK4(V) RK4 error(V)"
    )

    errors = []

    for h in sizes:

        t, e, r, x = solve(h)

        a = abs(e[-1] - x[-1])
        b = abs(r[-1] - x[-1])

        errors.append((a, b))

        print(
            f"{h:g} {len(t)-1} "
            f"{e[-1]:.12f} {a:.8e} "
            f"{r[-1]:.12f} {b:.8e}"
        )

    print("\n=== ANALYTICAL VERIFICATION ===")

    analytical = (
        Vs + (V0 - Vs) * math.exp(-t_end / tau)
    )

    print(
        f"Exact at {t_end:g} s: "
        f"{x[-1]:.12f} V"
    )

    print(
        f"Time constants elapsed: "
        f"{t_end/tau:g}"
    )

    print(
        f"Final charging level: "
        f"{100*analytical/Vs:.2f}% "
        f"of supply voltage"
    )

    print(
        f"Analytical cross-check difference: "
        f"{abs(analytical-x[-1]):.3e} V"
    )

    assert math.isclose(
        analytical, x[-1],
        rel_tol=1e-12,
        abs_tol=1e-12
    )

    assert all(b < a for a, b in errors)

    assert all(
        errors[i+1][j] < errors[i][j]
        for i in range(len(errors)-1)
        for j in range(2)
    )

    print(
        "PASS: Analytical agreement "
        "and decreasing errors."
    )

    print("\n=== CONVERGENCE ANALYSIS ===")

    for i in range(len(sizes)-1):

        a, b = (
            np.array(errors[i])
            / errors[i+1]
        )

        print(
            f"h {sizes[i]:g} -> "
            f"{sizes[i+1]:g}: "
            f"Euler ratio={a:.4f}, "
            f"order={math.log2(a):.4f}; "
            f"RK4 ratio={b:.4f}, "
            f"order={math.log2(b):.4f}"
        )

    t, e, r, x = solve(sizes[0])

    print(
        f"Maximum grid errors at h={sizes[0]:g} s: "
        f"Euler={max(abs(e-x)):.8f} V; "
        f"RK4={max(abs(r-x)):.8f} V"
    )

    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        t, e, "o-",
        label="Euler",
        color="#C87932",
        markersize=4
    )

    ax.plot(
        t, r, "s--",
        label="RK4",
        color="#269B8E",
        markersize=4
    )

    ax.plot(
        t, x, ":",
        label="Analytical",
        color="#315C8A",
        linewidth=2
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Capacitor voltage (V)")
    ax.set_title("RC Circuit Charging")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        figures / "rc_charging.png",
        dpi=200
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.loglog(
        sizes,
        np.array(errors)[:, 0],
        "o-",
        label="Euler",
        color="#C87932"
    )

    ax.loglog(
        sizes,
        np.array(errors)[:, 1],
        "s--",
        label="RK4",
        color="#269B8E"
    )

    ax.set_xlabel("Step size (s)")
    ax.set_ylabel("Final absolute error (V)")
    ax.set_title("Numerical Error Convergence")
    ax.legend()
    ax.grid(alpha=0.2, which="both")

    fig.tight_layout()

    fig.savefig(
        figures / "rc_error.png",
        dpi=200
    )

    plt.close(fig)

    print("\n=== SOFTWARE VERSIONS ===")
    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("Matplotlib:", matplotlib.__version__)

    print("\nSaved:")
    print("figures/rc_charging.png")
    print("figures/rc_error.png")


if __name__ == "__main__":
    main()
