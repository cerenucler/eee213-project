---
title: RC Charging — Numerical Problem 8
---
# 1. Problem statement
A series RC circuit is connected to a constant DC source. Ideal components, no leakage or wire resistance. Parameters retained from Week 9: Vs = 10 V, R = 1000 Ω, C = 0.001 F, Vc(0) = 0 V, final time = 5 s. These are stated assumptions. Unknown: capacitor voltage Vc (V), between 0 and 10 V. Calculate the final voltage and compare Euler and RK4 accuracy.

# 2. Derivation
KVL: Vs = Vr + Vc. Ohm's law: Vr = iR. Capacitor law: i = C dVc/dt. Substitution gives RC dVc/dt = Vs − Vc. Thus g(t,Vc) = (Vs − Vc)/(RC) in V/s. RC = 1 s. Separating variables and integrating with Vc(0)=0 gives Vc(t)=Vs(1−exp(−t/RC)).

# 3. Method
Explicit Euler: x_next = x + h g(t,x). RK4: k1=g(t,x), k2=g(t+h/2,x+h k1/2), k3=g(t+h/2,x+h k2/2), k4=g(t+h,x+h k3); x_next=x+h(k1+2k2+2k3+k4)/6. Step sizes 0.2, 0.1, 0.05, 0.025 s; stop at 5 s. Run `python code/numerical.py` from the repository root.


# 4. Results

| h (s) | Steps | Euler (V) | Euler error (V) | RK4 (V) | RK4 error (V) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 25 | 9.962221068137 | 2.96005381e-02 | 9.932615221096 | 5.30891299e-06 |
| 0.1 | 50 | 9.948462247927 | 1.58417179e-02 | 9.932620224832 | 3.05176696e-07 |
| 0.05 | 100 | 9.940794707797 | 8.17417779e-03 | 9.932620511715 | 1.82937523e-08 |
| 0.025 | 200 | 9.936770006130 | 4.14947612e-03 | 9.932620528889 | 1.11976206e-09 |



![Charging curves](figures/rc_charging.png)

Capacitor voltage (V) versus time (s) for a series RC charging circuit, comparing Euler, RK4 and the analytical solution using h = 0.2 s. The voltage approaches the 10 V supply voltage. RK4 agrees more closely with the analytical solution than Euler.

![Error versus step size](figures/rc_error.png)

Final absolute error (V) versus step size (s), on logarithmic axes. RK4 error decreases more rapidly.

# 5. Verification
Exact analytical solution at 5 s: 9.932620530009 V. At h=0.025 s the differences are 4.14947612e-03 V (Euler) and 1.11976206e-09 V (RK4). Successive error ratios are 1.8685, 1.9380, 1.9699 (Euler) and 17.3962, 16.6820, 16.3372 (RK4). Observed orders for the final pair are 0.9781 and 4.0301, respectively. Full output: [console log](numerical_output.txt).

# 6. Interpretation
At five time constants the capacitor reaches 99.33% of the supply voltage. The charging current decreases over time. Capacitor leakage is neglected; real leakage can lower steady-state voltage.

Sources: EEE213 Week 6 and Week 11 course notes;
Week 9 RC charging script.

AI assistance: ChatGPT helped extend the script,
prepare the page and explain the calculations.
The numerical script was executed locally, and
the results were checked against the analytical
solution and expected convergence orders.

[Back to Home](index.html)

[Code and Reproducibility](code.md)
