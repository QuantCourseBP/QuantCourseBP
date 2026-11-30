# Assignment 6 — Milstein Monte Carlo

Student ID **83019cd** · Group 3

Open [assignment_6.ipynb](assignment_6.ipynb) in the course Python environment.
The notebook derives the Milstein step, prices a European call against
Black–Scholes, and plots the mean absolute terminal spot error for Euler and
Milstein using coupled Brownian paths. The notebook includes the computed
prices, convergence errors, and fitted orders.

The shared implementation lives in
[src/numerical_method.py](../../../src/numerical_method.py). Set
`MCParams(evolve_spot_method=MCNumMethod.MILSTEIN)` to use it with the existing
Monte Carlo pricer.

Run the assignment tests from the repository root.

```sh
venv_quant_course_v312/bin/python -m pytest homeworks/83019cd/assignment_6 -q
```
