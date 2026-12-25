---
layout: default
title: Home
permalink: /index.html
---

<section class="hero">
  <div class="eyebrow">
    EEE213 | Scientific Programming
  </div>

  <h1>
    From Scientific Programming
    to Engineering Applications
  </h1>

  <p>
    A reproducible engineering portfolio combining
    numerical circuit analysis, machine learning,
    scientific visualization and model verification.
  </p>

  <p>
    Ceren Üçler |
    Electrical and Electronics Engineering |
    İzmir Kâtip Çelebi University
  </p>

  <div class="button-row">
    <a class="button" href="model.html">
      Explore EV Research
    </a>
    <a class="button" href="fuel-consumption.html">Explore Fuel Research</a>
    <a class="button secondary" href="coursework.html">
      Explore Coursework
    </a>
    <a class="button secondary"
       href="https://github.com/cerenucler/eee213-project">
      GitHub Repository
    </a>
  </div>
</section>

<div class="metrics">

  <div class="metric">
    <strong>1,197</strong>
    <span>Electric vehicle records</span>
  </div>

  <div class="metric">
    <strong>0.7819</strong>
    <span>EV test R²</span>
  </div>

  <div class="metric">
    <strong>0.2736</strong>
    <span>EV test MAE (km/kWh)</span>
  </div>

</div>

## Final Term Project

The final project combines a numerical engineering
problem and a supervised machine learning study,
supported by reproducible Python code, independent
checks and quantitative interpretation.

<div class="project-grid">

  <article class="project-card">
    <span class="tag">Numerical Computing</span>
    <h3>RC Circuit Charging</h3>
    <img src="figures/rc_charging.png"
         alt="Euler, RK4 and analytical RC charging curves">
    <p>
      Euler and Runge-Kutta methods,
      analytical verification and convergence.
    </p>
    <a href="numerical.html">
      Read numerical study
    </a>
  </article>

  <article class="project-card">
    <span class="tag">Machine Learning</span>
    <h3>Electric Vehicle Energy Efficiency</h3>
    <img src="figures/ev_model_comparison.png"
         alt="Validation and test MAE comparison">
    <p>
      Group-aware evaluation, Random Forest,
      model comparison and diagnostics.
    </p>
    <a href="model.html">
      Read machine learning study
    </a>
  </article>

</div>

<article class="project-card fuel-feature">
  <div>
    <span class="tag">Machine Learning · Follow-up study</span>
    <h3>Vehicle Fuel Consumption</h3>
    <p>Across 22,522 Canadian vehicle records, three models predicted combined fuel consumption from technical specifications. Random Forest achieved a test MAE of 0.537 L/100 km on unseen make–model groups.</p>
    <a href="fuel-consumption.html">Read the fuel consumption study</a>
  </div>
  <img src="fuel/figures/comparison.png" alt="Random Forest had the lowest validation and test errors among the three models and the baseline">
</article>

## Numerical Problem — Abstract

The charging behaviour of an ideal series RC circuit
was investigated using explicit Euler and fourth-order
Runge-Kutta methods. Numerical results were compared
with the analytical solution and verified through
step-size refinement. At 5 s, the analytical capacitor
voltage was 9.932620530009 V. With a step size of
0.025 s, RK4 achieved a final absolute error of
1.11976206e-09 V, compared with 4.14947612e-03 V
for Euler. The observed convergence rates agreed
with theoretical expectations. The analysis assumes
ideal components and does not include leakage,
temperature effects or component tolerances.

[Read the complete numerical study](numerical.html).

## Machine Learning — Abstract

This study predicts electric vehicle energy efficiency
from published technical specifications using
the EV Energy Efficiency Dataset. A Dummy baseline,
Linear Regression, Random Forest and K-Nearest
Neighbors were evaluated using group-aware
cross-validation. Random Forest was selected by
its lowest mean validation MAE before test evaluation.
On 245 held-out records, it achieved a test MAE of
0.2736 km/kWh and R² of 0.7819, reducing test MAE
by 60.3026% relative to the baseline.
Limitations include published rather than individual
real-world ratings, related vehicle variants and
remaining model variance.

[Read the complete machine learning study](model.html).

## Coursework and Academic Development

The final project integrates the scientific programming
principles developed throughout EEE213.

Earlier power-plant regression experiments, method
presentations and numerical exercises are preserved
separately from the final electric vehicle study.

[Explore previous coursework](coursework.html).

## Project Resources

<div class="project-grid">

  <article class="project-card">
    <span class="tag">Communication</span>
    <h3>Presentations</h3>
    <p>
      Previous Random Forest presentations
      and final project presentation.
    </p>
    <a href="presentation.html">
      View presentations
    </a>
  </article>

  <article class="project-card">
    <span class="tag">Reproducibility</span>
    <h3>Code & Sources</h3>
    <p>
      Python scripts, run commands, references,
      dataset documentation and AI-use statement.
    </p>
    <a href="code.html">
      View technical resources
    </a>
  </article>

</div>
