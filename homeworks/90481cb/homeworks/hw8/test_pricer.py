import numpy as np
import pytest

import sys
sys.path.append('.')
from src.pricer import *
from src.model import BSVolModel
from src.market_data import MarketData

MarketData.initialize()

class TestAsianPricer:
    @pytest.mark.parametrize('strike', [100])
    @pytest.mark.parametrize('num_mon', [100])
    @pytest.mark.parametrize('expiry', [1])
    @pytest.mark.parametrize('long_short', [LongShort.LONG, LongShort.SHORT])
    def test_barrier_pairity(self, strike, num_mon, expiry, long_short):
        und = Stock.TEST_COMPANY
        direction = 1 if long_short == LongShort.LONG else -1
        
        c_call = AsianContract(und, PutCallFwd.CALL, long_short, strike, expiry, num_mon)
        c_put = AsianContract(und, PutCallFwd.PUT, long_short, strike, expiry, num_mon)

        params = Params()
        model = BSVolModel(und)

        # C-P = e^{-rT}E[X-K]
        spot = model.spot
        timeline = c_call.get_timeline()
        rate = model.risk_free_rate

        expected_avg = expected_avg = spot / len(timeline) * sum(np.exp(rate * t) for t in timeline)
        assert np.isclose(AsianMomentMatchingPricer(c_call, model, params).calc_fair_value()-AsianMomentMatchingPricer(c_put, model, params).calc_fair_value(),
                          direction*np.exp(-rate*expiry)*(expected_avg-strike))


