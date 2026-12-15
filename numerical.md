---
layout: default
permalink: /numerical.html
title: Numerical Analysis
---

# Numerical Analysis of an RC Charging Circuit

## 1. Physical problem

This study investigates the charging behaviour
of a series resistor-capacitor (RC) circuit
connected to a constant DC voltage source.

| Parameter | Value |
|---|---:|
| Supply voltage | 10 V |
| Resistance | 1000 ohm |
| Capacitance | 0.001 F |
| Initial capacitor voltage | 0 V |
| Time constant | 1 s |
| Simulation duration | 5 s |

The objective is to compare the accuracy and
convergence of explicit Euler and fourth-order
Runge-Kutta (RK4) methods.

## 2. Mathematical derivation

Kirchhoff's Voltage Law gives:

    Vs = VR + VC

Using Ohm's law and the capacitor current relation:

    VR = R i
    i = C dVC/dt

Substitution gives:

    Vs = RC dVC/dt + VC

The governing differential equation is:

    dVC/dt = (Vs - VC)/(RC)

The time constant is tau = RC = 1 s.

Separating variables and applying the
initial condition VC(0) = V0 gives:

    VC(t) = Vs + (V0 - Vs) exp(-t/tau)

For the selected parameters:

    VC(t) = 10(1 - exp(-t))

Time is measured in seconds and voltage
in volts.

## 3. Numerical methods

Let f(t,V) = (Vs - V)/tau.

### Explicit Euler

    V[n+1] = V[n] + h f(t[n],V[n])

Euler estimates the next voltage using
the slope at the beginning of each step.

### Fourth-order Runge-Kutta

    k1 = f(t[n], V[n])
    k2 = f(t[n]+h/2, V[n]+h*k1/2)
    k3 = f(t[n]+h/2, V[n]+h*k2/2)
    k4 = f(t[n]+h, V[n]+h*k3)

    V[n+1] = V[n] + h*(k1+2*k2+2*k3+k4)/6

RK4 combines intermediate slope estimates
to achieve higher numerical accuracy.

## 4. Results

The analytical capacitor voltage at 5 s
is 9.932620530009 V.

| h (s) | Steps | Euler (V) | Euler error (V) | RK4 (V) | RK4 error (V) |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 25 | 9.962221068137 | 2.96005381e-02 | 9.932615221096 | 5.30891299e-06 |
| 0.1 | 50 | 9.948462247927 | 1.58417179e-02 | 9.932620224832 | 3.05176696e-07 |
| 0.05 | 100 | 9.940794707797 | 8.17417779e-03 | 9.932620511715 | 1.82937523e-08 |
| 0.025 | 200 | 9.936770006130 | 4.14947612e-03 | 9.932620528889 | 1.11976206e-09 |

![RC charging curves](figures/rc_charging.png)

**Figure 1.** Capacitor charging at h = 0.2 s.
RK4 closely follows the analytical solution.
The maximum grid errors are 0.40199441 V for
Euler and 0.00005797 V for RK4.
Source: code/numerical.py.

## 5. Verification and convergence

The numerical results are compared against
the independently derived analytical solution.

The scalar analytical calculation and NumPy
analytical evaluation agree with a printed
difference of 0.000e+00 V.

The final absolute error decreases with every
step-size reduction for both methods.

| Step-size change (s) | Euler error ratio | Euler order | RK4 error ratio | RK4 order |
|---|---:|---:|---:|---:|
| 0.2 to 0.1 | 1.8685 | 0.9019 | 17.3962 | 4.1207 |
| 0.1 to 0.05 | 1.9380 | 0.9546 | 16.6820 | 4.0602 |
| 0.05 to 0.025 | 1.9699 | 0.9781 | 16.3372 | 4.0301 |

The observed convergence order is calculated as:

    p = log2(error(h)/error(h/2))

The observed orders approach the theoretical
first-order Euler and fourth-order RK4 rates.

![Numerical convergence](figures/rc_error.png)

**Figure 2.** Final absolute voltage error
against step size on logarithmic axes.
At h = 0.025 s, RK4 achieves an error of
1.11976206e-09 V, compared with
4.14947612e-03 V for Euler.
Source: code/numerical.py.

## 6. Physical interpretation and limitations

After five time constants, the capacitor
reaches 99.33% of the supply voltage.

The voltage increases rapidly initially and
then approaches the supply voltage asymptotically.

RK4 is more accurate at the tested step sizes,
although it requires more slope evaluations.

The circuit assumes ideal resistance, capacitance
and a constant voltage source. Leakage current,
component tolerances and temperature effects
are not included.

The results verify the mathematical model
rather than a physical laboratory measurement.

## Claim, evidence and limitation

**Claim:** RK4 provides a more accurate solution
than explicit Euler for the tested RC circuit.

**Evidence:** At h = 0.025 s, RK4 has a final
absolute error of 1.11976206e-09 V, compared
with 4.14947612e-03 V for Euler.

**Limitation:** The comparison applies to
the specified ideal RC model and tested steps.

## Reproduce the results

    python code/numerical.py

- [Python source](code/numerical.py)
- [Recorded numerical output](results/numerical_output.txt)
- [Code and references](code.html)
- [Home](index.html)
