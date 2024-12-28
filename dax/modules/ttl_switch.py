from artiq.coredevice.ttl import TTLOut
from dax.modules.binary_state_controller import BinaryStateControllerRealtimeModule

from dax.experiment import *
import numpy as np


class TTLSwitchModule(DaxModule):
    """A wrapper module for a TTL output used as a binary (on/off) switch
    Implements state set with latency compensation
    Implements active high/low handling
    Implements default switch state for dax_init
    """

    SW_TYPE = TTLOut
    """Switch device type."""

    # Dataset keys
    ACTIVE_LOW_KEY = 'active_low'
    LATENCY_MU_KEY = 'latency_mu'

    # Module variables
    _sw_latency_mu: np.int64 = 0
    _sw: TTLOut
    _active_low: bool

    kernel_invariants = {'_sw_latency_mu', '_active_low'}

    def build(self, *, sw_key: str, active_low: bool = False,  # type: ignore[override]
              sw_latency_mu: np.int64 = 0, **kwargs) -> None:
        super(TTLSwitchModule, self).build(**kwargs)
        assert isinstance(sw_key, str)
        assert isinstance(active_low, bool)
        assert isinstance(sw_latency_mu, int)

        # Obtain switch device
        self._sw: TTLOut = self.get_device(sw_key, self.SW_TYPE)
        self.update_kernel_invariants('_sw')
        # Store build parameters
        self._set_active_low(active_low)
        self.set_sw_latency_mu(sw_latency_mu)

    def init(self, **kwargs) -> None:
        # Fetch parameters from dataset
        self.set_sw_latency_mu(self.fetch_sw_latency_mu())
        self._set_active_low(self.fetch_active_low())

    def post_init(self) -> None:
        pass

    """Dataset functionality"""
    @host_only
    def fetch_sw_latency_mu(self, default: np.int64 = None) -> np.int64:  # type: ignore[assignment]
        """Fetch the switch latency from the dataset
        :param default: default value if the key is not found
        """
        if default is None:
            default = self.sw_latency_mu()
        assert isinstance(default, (int, np.int64)), f'default: {default} is not an int'
        return np.int64(self.get_dataset_sys(self.LATENCY_MU_KEY, np.int64(default)))

    def fetch_sw_latency(self, default: float = None) -> float:   # type: ignore[assignment]
        """Fetch the switch latency from the dataset
        :param default: default value if the key is not found
        """
        assert isinstance(default, (float, int)), f'default: {default} is not a float'
        default_mu = self.core.seconds_to_mu(default)
        return float(self.core.mu_to_seconds(self.fetch_sw_latency_mu(default_mu)))

    @host_only
    def fetch_active_low(self, default: bool = None) -> bool:  # type: ignore[assignment]
        """Fetch the active low setting from the dataset
        :param default: default value if the key is not found
        """
        if default is None:
            default = self.active_low()
        assert isinstance(default, bool), f'default: {default} is not a bool'
        return bool(self.get_dataset_sys(self.ACTIVE_LOW_KEY, default))

    @host_only
    def store_sw_latency_mu(self, latency: np.int64) -> None:
        """Store the switch latency in the dataset
        :param latency: switch latency in machine units
        """
        assert isinstance(latency, (int, np.int64)), f'latency: {latency} is not an int'
        self.set_dataset_sys(self.LATENCY_MU_KEY, latency)

    @host_only
    def store_sw_latency(self, latency: float) -> None:
        """Store the switch latency in the dataset
        :param latency: switch latency in seconds
        """
        assert isinstance(latency, (float, int)), f'latency: {latency} is not a float'
        self.store_sw_latency_mu(self.core.seconds_to_mu(latency))

    @portable
    def sw_latency_mu(self) -> TInt64:
        """Get the switch latency"""
        return self._sw_latency_mu

    @portable
    def sw_latency(self) -> TFloat:
        """Get the switch latency"""
        return self.core.mu_to_seconds(self._sw_latency_mu)

    @portable
    def active_low(self) -> TBool:
        """Get the active low setting"""
        return self._active_low

    @portable
    def current_state(self) -> TBool:
        """Get the current state of the switch"""
        return self._current_state

    @host_only
    def set_sw_latency_mu(self, latency: np.int64) -> None:
        """Set the switch latency
        Only set sw latency in the host so self._sw_latency_mu is kernel invariant
        :param latency: switch latency in machine units
        """
        assert isinstance(latency, (int, np.int32, np.int64)), f'latency: {latency} is not an int'
        self._sw_latency_mu = latency

    @host_only
    def set_sw_latency(self, latency: float) -> None:
        """Set the switch latency
        :param latency: switch latency in seconds
        """
        assert isinstance(latency, (float, np.int32, np.int64)), f'latency: {latency} is not a float'
        self.set_sw_latency_mu(self.core.seconds_to_mu(latency))

    @host_only
    def _set_active_low(self, active_low: bool) -> None:
        """Set the active low setting
        :param active_low: active low setting
        """
        assert isinstance(active_low, bool), f'active_low: {active_low} is not a bool'
        self._active_low = active_low

    """Module functionality"""
    @kernel
    def set_realtime(self, state: TBool, realtime: TBool = False):
        """Set SW output state
        :param state: the state to set
        :param realtime: :const:`True` to compensate for switch turnon latency
        """
        if realtime:
            # Compensate for switch turnon latency by rolling back RTIO clock
            delay_mu(-self._sw_latency_mu)

        self.set(state=state)

        if realtime:
            # Return RTIS clock to original time
            delay_mu(self._sw_latency_mu)

    @kernel
    def set(self, state: TBool):
        """Set SW output state without realtime compensation
        :param state: the state to set
        """
        # Set output Sw
        new_state = state != self._active_low
        self._current_state = new_state
        self._sw.set_o(new_state)


class TTLSwitchBSCModule(TTLSwitchModule, BinaryStateControllerRealtimeModule):
    '''A TTL switch module with binary state controller functionality'''

    def build(self, **kwargs) -> None:  # type: ignore[override]
        super(TTLSwitchBSCModule, self).build(set_cb=self.set_realtime, **kwargs)

    def init(self, force: bool = False, **kwargs) -> None:
        super(TTLSwitchBSCModule, self).init(force=force, **kwargs)
