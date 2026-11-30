import pytest

from src.contract import AsianContract, EuropeanBarrierContract, EuropeanContract
from src.enums import GreekMethod, InOut, LongShort, MCNumMethod, PutCallFwd, Stock, UpDown
from src.market_data import MarketData
from src.model import BSVolModel, FlatVolModel
from src.numerical_method import MCParams
from src.pricer import GenericMCPricer


@pytest.fixture
def market():
    MarketData.initialize()
    underlying = Stock.TEST_COMPANY
    return underlying, FlatVolModel(underlying)


@pytest.mark.parametrize("scheme", list(MCNumMethod))
@pytest.mark.parametrize("control_variate", [False, True])
def test_scaled_call_delta_agrees_and_simulates_once(market, monkeypatch, scheme, control_variate):
    underlying, model = market
    initial_spot = model.spot
    contract = EuropeanContract(underlying, PutCallFwd.CALL, LongShort.LONG, initial_spot, 1.0)
    params = MCParams(seed=7, num_of_path=100, tenor_frequency=8, control_variate=control_variate,
                      evolve_spot_method=scheme)
    pricer = GenericMCPricer(contract, model, params)
    expected = pricer.calc_delta(GreekMethod.BUMP)

    simulate = pricer.mc_method.simulate_spot_paths
    calls = []

    def record_simulation():
        calls.append(model.spot)
        return simulate()

    monkeypatch.setattr(pricer.mc_method, "simulate_spot_paths", record_simulation)
    assert pricer.calc_delta(GreekMethod.PATH_SCALING) == pytest.approx(expected, abs=1e-12)
    assert calls == [initial_spot]
    assert model.spot == initial_spot


def test_scaled_delta_reprices_all_asian_fixings(market):
    underlying, flat_model = market
    model = BSVolModel(underlying)
    contract = AsianContract(underlying, PutCallFwd.PUT, LongShort.SHORT, flat_model.spot, 1.0, 4)
    params = MCParams(num_of_path=100, tenor_frequency=8, evolve_spot_method=MCNumMethod.EXACT)
    pricer = GenericMCPricer(contract, model, params)
    assert pricer.calc_delta(GreekMethod.PATH_SCALING) == pytest.approx(
        pricer.calc_delta(GreekMethod.BUMP), abs=1e-12
    )


def test_scaled_delta_carries_bump_to_initial_barrier_fixing(market):
    underlying, model = market
    contract = EuropeanBarrierContract(underlying, PutCallFwd.PUT, LongShort.LONG,
                                       1.2 * model.spot, 1.0, 4, model.spot, UpDown.UP, InOut.OUT)
    params = MCParams(num_of_path=100, tenor_frequency=8, evolve_spot_method=MCNumMethod.EXACT)
    pricer = GenericMCPricer(contract, model, params)
    expected = pricer.calc_delta(GreekMethod.BUMP)
    assert pricer.calc_delta(GreekMethod.PATH_SCALING) == pytest.approx(expected, abs=1e-12)
