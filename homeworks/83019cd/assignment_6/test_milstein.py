import numpy as np
import pytest

from src.contract import EuropeanContract
from src.enums import LongShort, MCNumMethod, PutCallFwd, Stock
from src.market_data import MarketData
from src.model import BSVolModel, FlatVolModel
from src.numerical_method import MCMethodBS, MCMethodFlatVol, MCParams
from src.pricer import EuropeanAnalyticPricer, GenericMCPricer, Params


def option_setup(model_class=FlatVolModel):
    MarketData.initialize()
    underlying = Stock.TEST_COMPANY
    model = model_class(underlying)
    contract = EuropeanContract(underlying, PutCallFwd.CALL, LongShort.LONG, model.spot, 1.0)
    return contract, model


@pytest.mark.parametrize("method_class, model_class", [
    (MCMethodFlatVol, FlatVolModel),
    (MCMethodBS, BSVolModel),
])
def test_milstein_step(method_class, model_class):
    contract, model = option_setup(model_class)
    params = MCParams(evolve_spot_method=MCNumMethod.MILSTEIN)
    method = method_class(contract, model, params)
    # With a zero shock, the correction still contributes -sigma² S dt / 2.
    dt = 0.25
    vol = model.get_vol(contract.strike, contract.expiry)
    assert method.evolve_simulated_spot(0.5, 0.75, model.spot, 0.0) == pytest.approx(
        model.spot * (1 + (model.risk_free_rate - 0.5 * vol**2) * dt)
    )

    shocks = np.array([-2.0, 1.0, 2.0])
    expected = model.spot * (
        1 + model.risk_free_rate * dt + vol * shocks * np.sqrt(dt)
        + 0.5 * vol**2 * dt * (shocks**2 - 1)
    )
    np.testing.assert_allclose(method.evolve_simulated_spot(0.5, 0.75, model.spot, shocks), expected)


def test_milstein_price_matches_black_scholes_within_sampling_tolerance():
    contract, model = option_setup()
    params = MCParams(seed=42, num_of_path=20_000, tenor_frequency=32,
                      standardize=False, antithetic=False, evolve_spot_method=MCNumMethod.MILSTEIN)
    analytic = EuropeanAnalyticPricer(contract, model, Params()).calc_fair_value()
    estimate, (lower, upper) = GenericMCPricer(contract, model, params).calc_fair_value_with_ci()
    # A fixed-seed integration check with a four standard-error tolerance.
    standard_error = (upper - lower) / (2 * 1.96)
    assert abs(estimate - analytic) < 4 * standard_error
