# Assignment 7 — Monte Carlo Delta by path scaling

Student ID **83019cd** · Group 3

The [notebook](assignment_7.ipynb) derives the path-scaling Delta and
benchmarks it against central bump and revaluation for a European call.
It includes the computed Deltas and median wall-clock timings.

Use `pricer.calc_delta(GreekMethod.PATH_SCALING)` on a `GenericMCPricer`.
The implementation simulates once and reprices the payoffs after scaling
the initial spot and all simulated fixings. The existing
`GreekMethod.BUMP` remains available as the benchmark.

Run the assignment tests from the repository root.

```sh
venv_quant_course_v312/bin/python -m pytest homeworks/83019cd/assignment_7 -q
```
