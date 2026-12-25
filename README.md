# EEE213 Scientific Programming

**Ceren Üçler**

Electrical and Electronics Engineering
İzmir Kâtip Çelebi University

## Project website

https://cerenucler.github.io/eee213-project/

## Final term project

The original submission includes two engineering studies:

- Numerical analysis of an RC charging circuit
  using Euler and fourth-order Runge-Kutta methods.
- Electric vehicle energy efficiency prediction
  using supervised machine learning.

The selected Random Forest model achieved a
held-out test MAE of 0.2736 km/kWh and
a test R-squared of 0.7819.

## Follow-up study · Vehicle fuel consumption

[Read the study](https://cerenucler.github.io/eee213-project/fuel-consumption.html) · [Data card and reproduction instructions](fuel/README.md)

Three regression models were evaluated on 22,522 liquid-fuel vehicle records.
Random Forest had the lowest grouped validation MAE. On 4,224 held-out
records, its MAE was 0.5368 L/100 km and R² was 0.9252.
This extension has its own Python 3.12 environment and runner in `fuel/`.
The original RC and EV workflow is unchanged.

## Repository structure

- code/ - Final project Python scripts
- data/ - EV dataset and licence documentation
- figures/ - Scientific visualizations
- results/ - Recorded experimental results
- lab/ - Previous coursework scripts
- archive/week11/ - Previous project snapshot
- assets/ - Website styling
- _layouts/ - Shared website template

## Reproducibility

See code.md for installation, execution commands,
software versions, references and AI-use disclosure.

## Previous coursework

Earlier Random Forest power-plant experiments,
numerical studies and presentations are preserved
separately from the final EV project.
