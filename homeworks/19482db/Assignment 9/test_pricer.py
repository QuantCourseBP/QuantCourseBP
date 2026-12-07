import numpy as np
import pytest
from pricer import *
from scipy.stats import norm
from contract import EuropeanDigitalContract
from model import MarketModel
from src.enums import Stock, PutCallFwd, LongShort


# TASK:
# 1. Create put-call parity test for fair value and all greeks using various underlying, strike, expiry.


@pytest.mark.parametrize('underlying', [Stock.BLUECHIP_BANK, Stock.TIPTOP_SOLUTIONS])
@pytest.mark.parametrize('strike_over_spot', np.arange(0.5, 2.0, 0.5))
@pytest.mark.parametrize('expiry', np.arange(0.5, 2.5, 0.5))
class TestPutCallParity:
    def test_analytic_pricer(self, underlying, strike_over_spot, expiry):
        pricer = dict()
        result = dict()
        params = Params()
        model = MarketModel(underlying)
        strike = strike_over_spot * model.spot
        contract = ForwardContract(underlying, LongShort.LONG, strike, expiry)
        pricer['fwd'] = ForwardAnalyticPricer(contract, model, params)
        contract = EuropeanContract(underlying, PutCallFwd.CALL, LongShort.LONG, strike, expiry)
        pricer['call'] = EuropeanAnalyticPricer(contract, model, params)
        contract = EuropeanContract(underlying, PutCallFwd.PUT, LongShort.SHORT, strike, expiry)
        pricer['put'] = EuropeanAnalyticPricer(contract, model, params)
        for deriv_type in pricer.keys():
            result[deriv_type] = dict()
            result[deriv_type]['fv'] = pricer[deriv_type].calc_fair_value()
            result[deriv_type]['delta'] = pricer[deriv_type].calc_delta()
            result[deriv_type]['gamma'] = pricer[deriv_type].calc_gamma()
            result[deriv_type]['vega'] = pricer[deriv_type].calc_vega()
            result[deriv_type]['theta'] = pricer[deriv_type].calc_theta()
            result[deriv_type]['rho'] = pricer[deriv_type].calc_rho()
        result_put_call = {key: result['call'].get(key, 0) + result['put'].get(key, 0)
                           for key in set(result['call']) | set(result['put'])}
        assert result_put_call == pytest.approx(result['fwd'], abs=1e-6)


@pytest.mark.parametrize(
    "underlying",
    [Stock.BLUECHIP_BANK, Stock.TIPTOP_SOLUTIONS],
)
@pytest.mark.parametrize("strike_over_spot", [0.5, 1.0, 1.5])
@pytest.mark.parametrize("expiry", [0.5, 1.0, 2.0])
@pytest.mark.parametrize(
    "option_type",
    [PutCallFwd.CALL, PutCallFwd.PUT],
)
def test_digital_fair_value(
    underlying, strike_over_spot, expiry, option_type
):
    model = MarketModel(underlying)
    strike = strike_over_spot * model.spot
    tau = expiry

    contract = EuropeanDigitalContract(
        underlying,
        option_type,
        LongShort.LONG,
        strike,
        expiry,
    )

    pricer = EuropeanDigitalAnalyticPricer(
        contract, model, Params()
    )

    d2 = (
        np.log(model.spot / strike)
        + (
            model.risk_free_rate
            - 0.5 * model.vol**2
        ) * tau
    ) / (model.vol * np.sqrt(tau))

    if option_type == PutCallFwd.CALL:
        expected = np.exp(-model.risk_free_rate * tau) * norm.cdf(d2)
    else:
        expected = np.exp(-model.risk_free_rate * tau) * norm.cdf(-d2)

    assert pricer.calc_fair_value() == pytest.approx(
        expected, abs=1e-10
    )

    
@pytest.mark.parametrize(
    "underlying",
    [Stock.BLUECHIP_BANK, Stock.TIPTOP_SOLUTIONS],
)
@pytest.mark.parametrize("strike_over_spot", [0.8, 1.0, 1.2])
@pytest.mark.parametrize("expiry", [0.5, 1.0])
class TestBarrierPricer:

    def test_up_in_out_put_parity(
        self, underlying, strike_over_spot, expiry
    ):
        model = MarketData.initialize() if False else MarketData
        und = underlying

        model = BSVolModel(und)
        strike = strike_over_spot * model.spot
        barrier = 1.2 * model.spot
        num_mon = 100
        params = Params()

        uip_contract = EuropeanBarrierContract(
            und,
            PutCallFwd.PUT,
            LongShort.LONG,
            strike,
            expiry,
            num_mon,
            barrier,
            UpDown.UP,
            InOut.IN,
        )

        uop_contract = EuropeanBarrierContract(
            und,
            PutCallFwd.PUT,
            LongShort.LONG,
            strike,
            expiry,
            num_mon,
            barrier,
            UpDown.UP,
            InOut.OUT,
        )

        uip_price = BarrierAnalyticPricer(
            uip_contract, model, params
        ).calc_fair_value()

        uop_price = BarrierAnalyticPricer(
            uop_contract, model, params
        ).calc_fair_value()

        vanilla_contract = EuropeanContract(
            und,
            PutCallFwd.PUT,
            LongShort.LONG,
            strike,
            expiry,
        )

        vanilla_price = EuropeanAnalyticPricer(
            vanilla_contract, model, params
        ).calc_fair_value()

        assert uip_price + uop_price == pytest.approx(
            vanilla_price,
            rel=1e-6,
            abs=1e-6,
        )
