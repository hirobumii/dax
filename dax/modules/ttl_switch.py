from artiq.coredevice.ttl import TTLOut
from dax.modules.binary_state_controller import BinaryStateControllerRealtimeModule

from dax.experiment import *
import numpy as np

import typing


__all__ = ['TTLSwitchModule', 'TTLSwitchBSCModule']


class TTLSwitchModule(DaxModule):
    """A wrapper module to use a TTL output as a binary (on/off) switch.

    Implements state set with latency compensation
    Implements active high/low handling
    Implements default switch state for dax_init
    """

    SW_TYPE = TTLOut
    """Switch device type."""

    # Dataset keys
    ACTIVE_LOW_KEY: typing.ClassVar[str] = 'active_low'
    LATENCY_MU_KEY: typing.ClassVar[str] = 'latency_mu'

    # Properties
    kernel_invariants = {'_sw_latency_mu', '_sw_latency', '_active_low', '_current_state'}

    def build(self, *, sw_key: str, active_low: bool = False,  # type: ignore[override]
              default_sw_latency_mu: np.int64 = 0, **kwargs) -> None:
        """Build the module

        :param sw_key: the key of the TTL output device
        :param active_low: :const:`True` if the switch is active low
        :param default_sw_latency_mu: the default switch latency in machine units
        """
        super(TTLSwitchModule, self).build(**kwargs)
        assert isinstance(sw_key, str)
        assert isinstance(active_low, bool)
        assert isinstance(default_sw_latency_mu, int)

        # Obtain switch device
        self._sw: TTLOut = self.get_device(sw_key, self.SW_TYPE)
        self.update_kernel_invariants('_sw')

        # Store attributes
        self._active_low: bool = active_low
        self._default_sw_latency_mu: np.int64 = default_sw_latency_mu

    def init(self, *, force: bool = False) -> None:
        """Initialize the module

        :param force: Not used, included for super() compatability with other Dax modules"""
        # Fetch parameters from dataset
        self._active_low = self.get_dataset_sys(self.ACTIVE_LOW_KEY, fallback=self._active_low)
        self._sw_latency_mu: np.int64 = self.get_sw_latency_mu()

        self.update_kernel_invariants('_active_low', '_sw_latency_mu')

    def post_init(self) -> None:
        pass

    """Dataset functionality"""
    @host_only
    def get_sw_latency_mu(self, default: typing.Optional[np.int64] = None) -> np.int64:
        """Get the switch latency from the dataset

        Safe to call during :func: `build`.

        :return: The stored switch latency in machine units or the default
        """
        latency_mu: np.int64  # Helps the type checker
        latency_mu = self.get_dataset_sys(self.LATENCY_MU_KEY, fallback=self._default_sw_latency_mu)
        return latency_mu

    def get_sw_latency(self, default: typing.Optional[float] = None) -> float:
        """Get the switch latency from the dataset

        Safe to call during :func: `build`.

        :return: The stored switch latency or the default
        """
        latency: float  # Helps the type checker
        latency = self.core.mu_to_seconds(self.get_sw_latency_mu())
        return latency

    @host_only
    def update_sw_latency_mu(self, latency_mu: np.int64) -> None:
        """Store the switch latency in machine units in the dataset

        :param latency_mu: switch latency in machine units
        """
        assert isinstance(latency_mu, (int, np.int64)), f'latency: {latency_mu} is not an int'
        self._sw_latency_mu = latency_mu
        self.set_dataset_sys(self.LATENCY_MU_KEY, latency_mu)

    @host_only
    def update_sw_latency(self, latency: float) -> None:
        """Store the switch latency in the dataset

        :param latency: switch latency in seconds
        """
        assert isinstance(latency, (float, int)), f'latency: {latency} is not a float'
        self.update_sw_latency_mu(self.core.seconds_to_mu(latency))

    @property
    def sw_latency_mu(self) -> TInt64:
        """Get the switch latency"""
        return self._sw_latency_mu

    @property
    def sw_latency(self) -> TFloat:
        """Get the switch latency"""
        return self.core.mu_to_seconds(self.sw_latency_mu)

    @property
    def active_low(self) -> TBool:
        """Get the active low setting"""
        return self._active_low

    @property
    def current_state(self) -> TBool:
        """Get the current state of the switch"""
        return self._current_state

    """Module functionality"""
    @kernel
    def set_realtime(self, state: TBool, realtime: TBool = False):
        """Set SW output state with realtime compensation.

        :param state: the state to set
        :param realtime: :const:`True` to compensate for switch turnon latency
        """
        if realtime:
            # Compensate for switch turnon latency by rolling back RTIO clock
            delay_mu(-self._default_sw_latency_mu)

        self.set(state=state)

        if realtime:
            # Return RTIS clock to original time
            delay_mu(self._default_sw_latency_mu)

    @kernel
    def set(self, state: TBool):
        """Set SW output state without realtime compensation.

        :param state: the state to set
        """
        # Set output Sw
        new_state = state != self._active_low
        self._current_state = new_state
        self._sw.set_o(new_state)


class TTLSwitchBSCModule(TTLSwitchModule, BinaryStateControllerRealtimeModule):
    '''A TTL switch module with binary state controller functionality.'''

    def build(self, **kwargs) -> None:  # type: ignore[override]
        super(TTLSwitchBSCModule, self).build(set_cb=self.set_realtime, **kwargs)

    def init(self, *, force: bool = False) -> None:
        super(TTLSwitchBSCModule, self).init(force=force)
