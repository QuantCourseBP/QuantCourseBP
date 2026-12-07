from __future__ import annotations

from abc import ABC, abstractmethod
import copy

import numpy as np
from scipy.stats import norm
from scipy.integrate import quad

from src.numerical_method import *
from src.pricer import EuropeanBarrierContract


# ============================================================
# BASE PRICER
# ============================================================

class Pricer(ABC):

    RELATIVE_BUMP_SIZE: float = 0.01

    def __init__(
        self,
        contract: Contract,
        model: MarketModel,
        params: Params
    ):
        self._contract = contract
        self._model = model
        self._params = params
        self.__valuation_time = 0.0

    @staticmethod
    def get_pricers() -> dict:
        return {
            cls.__name__: cls
            for cls in Pricer.__subclasses__()
        }

    @abstractmethod
    def calc_fair_value(self) -> float:
        pass

    def _create_bumped_pricer(self, model):
        return type(self)(
            self._contract,
            model,
            self._params
        )

    def calc_delta(self, method: GreekMethod) -> float:

        if method != GreekMethod.BUMP:
            self._raise_unsupported_greek_method_error(
                method, (GreekMethod.BUMP,)
            )

        h = self.RELATIVE_BUMP_SIZE * self._model.spot

        values = []

        for bump in (h, -h):
            model = copy.deepcopy(self._model)
            model.bump_spot(bump)

            pricer = self._create_bumped_pricer(model)
            values.append(pricer.calc_fair_value())

        return (values[0] - values[1]) / (2 * h)

    def calc_gamma(self, method: GreekMethod) -> float:

        if method != GreekMethod.BUMP:
            self._raise_unsupported_greek_method_error(
                method, (GreekMethod.BUMP,)
            )

        h = self.RELATIVE_BUMP_SIZE * self._model.spot

        values = []

        for bump in (h, -h):
            model = copy.deepcopy(self._model)
            model.bump_spot(bump)

            pricer = self._create_bumped_pricer(model)
            values.append(pricer.calc_fair_value())

        base_value = self.calc_fair_value()

        return (
            values[0] - 2 * base_value + values[1]
        ) / h**2

    def calc_vega(self, method: GreekMethod) -> float:

        if method != GreekMethod.BUMP:
            self._raise_unsupported_greek_method_error(
                method, (GreekMethod.BUMP,)
            )

        vol = self._model.get_vol(
            self._contract.strike,
            self._contract.expiry
        )

        h = self.RELATIVE_BUMP_SIZE * vol

        if h == 0:
            raise ValueError("Cannot calculate vega with zero volatility.")

        values = []

        for bump in (h, -h):
            model = copy.deepcopy(self._model)
            model.bump_volgrid(bump)

            pricer = self._create_bumped_pricer(model)
            values.append(pricer.calc_fair_value())

        return (values[0] - values[1]) / (2 * h)

    def calc_theta(self, method: GreekMethod) -> float:

        if method != GreekMethod.BUMP:
            self._raise_unsupported_greek_method_error(
                method, (GreekMethod.BUMP,)
            )

        h = 1.0 / 365.0

        bumped_pricer = copy.deepcopy(self)
        bumped_pricer.__valuation_time += h

        bumped_value = bumped_pricer.calc_fair_value()
        original_value = self.calc_fair_value()

        return (bumped_value - original_value) / h

    def calc_rho(self, method: GreekMethod) -> float:

        if method != GreekMethod.BUMP:
            self._raise_unsupported_greek_method_error(
                method, (GreekMethod.BUMP,)
            )

        h = self.RELATIVE_BUMP_SIZE * self._model.risk_free_rate

        if h == 0:
            h = 0.0001

        values = []

        for bump in (h, -h):
            model = copy.deepcopy(self._model)
            model.bump_rate(bump)

            pricer = self._create_bumped_pricer(model)
            values.append(pricer.calc_fair_value())

        return (values[0] - values[1]) / (2 * h)

    def _get_valuation_time(self) -> float:
        return self.__valuation_time

    def _raise_unsupported_greek_method_error(
        self,
        method,
        supported=None
    ) -> None:

        if supported is None:
            supported = (GreekMethod.BUMP,)

        raise ValueError(
            f"Unsupported GreekMethod {method} "
            f"for Pricer {type(self).__name__}. "
            f"Supported methods are: {', '.join(map(str, supported))}"
        )


# ============================================================
# EUROPEAN PDE PRICER
# ============================================================

class EuropeanPDEPricer(Pricer):

    def __init__(
        self,
        contract: EuropeanContract,
        model: MarketModel,
        params: PDEParams
    ):

        if not isinstance(contract, EuropeanContract):
            raise TypeError(
                "Contract must be EuropeanContract."
            )

        if not isinstance(params, PDEParams):
            raise TypeError(
                "Params must be PDEParams."
            )

        super().__init__(contract, model, params)

        self._derivative_type = contract.derivative_type
        self._bsPDE = BlackScholesPDE(contract, model, params)

        self.grid = self._bsPDE.grid

        self._initial_spot = model.spot

        self.und_step = params.und_step
        self.time_step = params.time_step

        self.stock_min = self._bsPDE.stock_min
        self.stock_max = self._bsPDE.stock_max

        self.method = params.method

    def calc_fair_value(self) -> float:

        # The PDE grid must already contain the solved values.
        # The numerical PDE solver is responsible for populating it.

        if self.grid is None or self.grid.size == 0:
            raise ValueError("PDE grid is empty.")

        if self.und_step <= 0:
            raise ValueError("Underlying grid step must be positive.")

        index = (
            self._initial_spot - self.stock_min
        ) / self.und_step

        down = int(np.floor(index))
        up = int(np.ceil(index))

        down = max(0, min(down, len(self.grid) - 1))
        up = max(0, min(up, len(self.grid) - 1))

        if down == up:
            return float(self.grid[down, 0])

        weight = index - down

        return float(
            self.grid[down, 0]
            + weight * (
                self.grid[up, 0] - self.grid[down, 0]
            )
        )


# ============================================================
# BARRIER PUT PRICER HELPERS
# ============================================================

class UpBarrierPutPricer(Pricer):
    """
    Common implementation for continuously monitored
    upper-barrier European put options.

    Barrier monitoring is handled using a Brownian bridge
    conditional crossing probability.
    """

    def __init__(
        self,
        contract: EuropeanBarrierContract,
        model: MarketModel,
        params: Params
    ):

        if not isinstance(contract, EuropeanBarrierContract):
            raise TypeError(
                "Contract must be EuropeanBarrierContract."
            )

        super().__init__(contract, model, params)

    def _get_inputs(self):

        S = float(self._model.spot)
        K = float(self._contract.strike)
        T = float(self._contract.expiry)

        barrier = self._contract.barrier

        # Barrier is an object, not necessarily a float.
        if hasattr(barrier, "barrier_level"):
            B = float(barrier.barrier_level)

        elif isinstance(barrier, dict):
            B = float(barrier["barrier_level"])

        else:
            B = float(barrier)

        r = float(self._model.risk_free_rate)
        sigma = float(self._model.get_vol(K, T))

        if S <= 0 or K <= 0 or B <= 0:
            raise ValueError(
                "Spot, strike and barrier must be positive."
            )

        if T <= 0:
            raise ValueError("Expiry must be positive.")

        if sigma <= 0:
            raise ValueError("Volatility must be positive.")

        # These implementations are specifically for upper barriers.
        up_down = getattr(self._contract, "up_down", None)

        if up_down is not None:
            direction = getattr(up_down, "value", up_down)

            if str(direction).upper() not in ("UP", "UPDOWN.UP"):
                raise ValueError(
                    "This implementation only supports upper barriers."
                )

        return S, K, T, B, r, sigma

    @staticmethod
    def _vanilla_put(S, K, T, r, sigma):

        sqrt_T = np.sqrt(T)

        d1 = (
            np.log(S / K)
            + (r + 0.5 * sigma**2) * T
        ) / (sigma * sqrt_T)

        d2 = d1 - sigma * sqrt_T

        return float(
            K * np.exp(-r * T) * norm.cdf(-d2)
            - S * norm.cdf(-d1)
        )

    @staticmethod
    def _up_and_in_put_value(S, K, T, B, r, sigma):
        """
        Price an upper-barrier knock-in put.

        Uses conditional Brownian bridge integration under
        the Black-Scholes risk-neutral measure.
        """

        if S >= B:
            return UpBarrierPutPricer._vanilla_put(
                S, K, T, r, sigma
            )

        a = np.log(B / S)
        vol_time = sigma * np.sqrt(T)

        drift = (
            r - 0.5 * sigma**2
        ) * T

        def integrand(z):

            terminal_spot = S * np.exp(
                drift + vol_time * z
            )

            payoff = max(K - terminal_spot, 0.0)

            if payoff == 0:
                return 0.0

            if terminal_spot >= B:
                crossing_probability = 1.0

            else:
                b = np.log(B / terminal_spot)

                crossing_probability = np.exp(
                    -2.0 * a * b / (sigma**2 * T)
                )

            return (
                payoff
                * crossing_probability
                * norm.pdf(z)
            )

        expected_payoff, _ = quad(
            integrand,
            -10.0,
            10.0,
            epsabs=1e-10,
            epsrel=1e-9,
            limit=150
        )

        return float(
            np.exp(-r * T) * expected_payoff
        )


# ============================================================
# UP-AND-IN PUT
# ============================================================

class BarrierUpInPutPricer(UpBarrierPutPricer):

    def calc_fair_value(self) -> float:

        S, K, T, B, r, sigma = self._get_inputs()

        return self._up_and_in_put_value(
            S, K, T, B, r, sigma
        )


# ============================================================
# UP-AND-OUT PUT
# ============================================================

class BarrierUpOutPutPricer(UpBarrierPutPricer):

    def calc_fair_value(self) -> float:

        S, K, T, B, r, sigma = self._get_inputs()

        vanilla_price = self._vanilla_put(
            S, K, T, r, sigma
        )

        knock_in_price = self._up_and_in_put_value(
            S, K, T, B, r, sigma
        )

        # In-out parity.
        return max(
            float(vanilla_price - knock_in_price),
            0.0
        )
