import numpy as np
import pytest

import sys
sys.path.append('.')
from src.pricer import *
from src.model import BSVolModel
from src.market_data import MarketData

MarketData.initialize()

class TestBarrierPricer:
    @pytest.mark.parametrize('strike', [100])
    @pytest.mark.parametrize('num_mon', [100])
    @pytest.mark.parametrize('expiry', [1])
    @pytest.mark.parametrize('barrier', np.linspace(100, 150, 10))
    def test_barrier_pairity(self, strike, num_mon, expiry, barrier):
        up_down = UpDown.UP
        dtype = PutCallFwd.PUT
        long_short = LongShort.LONG
        und = Stock.TEST_COMPANY
        
        contract_IN = EuropeanBarrierContract(und, dtype, long_short, strike, expiry,
                        num_mon, barrier, up_down, InOut.IN)
        contract_OUT = EuropeanBarrierContract(und, dtype, long_short, strike, expiry,
                        num_mon, barrier, up_down, InOut.OUT)
        contract_EU = EuropeanContract(und, dtype, long_short, strike, expiry)

        params = Params()
        model = BSVolModel(und)

        pricer_AN_IN = BarrierAnalyticPricer(contract_IN, model, params)
        pricer_AN_OUT = BarrierAnalyticPricer(contract_OUT, model, params)
        pricer_AN_EU = EuropeanAnalyticPricer(contract_EU, model, params)

        assert np.isclose(pricer_AN_IN.calc_fair_value() + pricer_AN_OUT.calc_fair_value(), pricer_AN_EU.calc_fair_value())


