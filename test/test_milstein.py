import pytest
from src.pricer import *

MarketData.initialize()


@pytest.mark.parametrize('method', [MCNumMethod.EULER, MCNumMethod.MILSTEIN, MCNumMethod.EXACT])
def test_mc_call_close_to_analytic(method):
    """Monte Carlo price of a European call with each evolve method is close to the Black-Scholes price."""
    model = BSVolModel(Stock.BLUECHIP_BANK)
    contract = EuropeanContract(Stock.BLUECHIP_BANK, PutCallFwd.CALL, LongShort.LONG, model.spot, 1.0)
    analytic = EuropeanAnalyticPricer(contract, model, Params()).calc_fair_value()
    params = MCParams(seed=1, num_of_path=4000, tenor_frequency=12, evolve_spot_method=method)
    fv, (low, high) = GenericMCPricer(contract, model, params).calc_fair_value_with_ci()
    assert low <= analytic <= high


def test_milstein_step_formula():
    """One Milstein step equals the Euler step plus 1/2 vol^2 S (z^2 - 1) dt."""
    model = BSVolModel(Stock.BLUECHIP_BANK)
    contract = EuropeanContract(Stock.BLUECHIP_BANK, PutCallFwd.CALL, LongShort.LONG, model.spot, 1.0)
    euler = MCMethodFlatVol(contract, model, MCParams(evolve_spot_method=MCNumMethod.EULER))
    milstein = MCMethodFlatVol(contract, model, MCParams(evolve_spot_method=MCNumMethod.MILSTEIN))
    vol = model.get_vol(contract.strike, contract.expiry)
    s, z, dt = 100.0, 1.3, 0.25
    expected = euler.evolve_simulated_spot(0.0, dt, s, z) + 0.5 * vol ** 2 * s * (z ** 2 - 1) * dt
    assert milstein.evolve_simulated_spot(0.0, dt, s, z) == pytest.approx(expected)
