# Assignment 9 — Continuously monitored upper-barrier puts

Student ID **83019cd** · Group 3

The [notebook](assignment_9.ipynb) derives the up-and-in and up-and-out
put prices and plots their convergence to zero and the vanilla put price,
respectively, as the barrier rises.

Use `BarrierAnalyticPricer` with a `EuropeanBarrierContract`, selecting
`PutCallFwd.PUT`, `UpDown.UP`, and either `InOut.IN` or `InOut.OUT`.
The prices use continuous monitoring, including the initial spot.

Run the parity, boundary, and quadrature checks from the repository root.

```sh
venv_quant_course_v312/bin/python -m pytest test/test_pricer.py::TestBarrierPricer -q
```
