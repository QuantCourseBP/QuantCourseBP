# Assignment 8 — Asian option moment matching

Student ID **83019cd** · Group 3

The [notebook](assignment_8.ipynb) compares the course moment-matching pricer
with exact-GBM Monte Carlo using a geometric Asian control variate. It
includes the simulated prices, pointwise uncertainty intervals and plots
for increasing volatility, denser fixings and longer averaging windows.

The parity test is in `TestAsianPricer` in
[test/test_pricer.py](../../../test/test_pricer.py). Run the Asian pricer
tests from the repository root.

```sh
venv_quant_course_v312/bin/python -m pytest test/test_pricer.py::TestAsianPricer -q
```
