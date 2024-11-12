import artiq.coredevice.ttl

from dax.experiment import *
import numpy as np


class TTLSwitchModule(DaxModule):
    """A wrapper module for a TTL output used as a binary (on/off) switch
    Implements state set with latency compensation
    Implements active high/low handling
    Implements default switch state for dax_init
    """

    SW_TYPE = artiq.coredevice.ttl.TTLOut
    """Switch device type."""

    ACTIVE_LOW_KEY = 'active_low'
    LATENCY_MU_KEY = 'latency'

    # Module variables
    _sw_latency_mu: np.int64 = 0

    kernel_invariants = {'_sw_latency_mu', '_active_low'}

    def build(self, *, sw_key: str, active_low: bool = False,  # type: ignore[override]
              sw_latency_mu: np.int64 = 0,
              default_state: bool = False,
              default_pulse_duration: float = 1 * ms, **kwargs) -> None:
        super(TTLSwitchModule, self).build(
            # Binary State Controller Args
            set_cb=self.set_realtime,
            set_safety_cb=self.set,
            default_state=default_state,
            default_pulse_duration=default_pulse_duration,
            **kwargs)
        assert isinstance(sw_key, str)
        assert isinstance(active_low, bool)
        assert isinstance(sw_latency_mu, int)

        # Obtain switch device
        self._sw = self.get_device(sw_key, self.SW_TYPE)
        self.update_kernel_invariants('_sw')

        # Store build parameters
        self._set_active_low(active_low)
        self.set_sw_latency_mu(sw_latency_mu)

    def init(self, force: bool = False) -> None:
        self.set_sw_latency_mu(self.fetch_sw_latency_mu())
        self._set_active_low(self.fetch_active_low())

        if force:
            self.init_kernel()

    @kernel
    def init_kernel(self):
        self.core.reset()
        self.core.break_realtime()
        self.reset()
        # Wait until event is submitted
        self.core.wait_until_mu(now_mu())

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
        assert isinstance(default, int)
        return np.int64(self.get_dataset_sys(self.LATENCY_MU_KEY, np.int64(default)))

    def fetch_sw_latency(self, default: float = None) -> float:   # type: ignore[assignment]
        """Fetch the switch latency from the dataset
        :param default: default value if the key is not found
        """
        assert isinstance(default, (float, int))
        default_mu = self.core.seconds_to_mu(default)
        return float(self.core.mu_to_seconds(self.fetch_sw_latency_mu(default_mu)))

    @host_only
    def fetch_active_low(self, default: bool = False) -> bool:
        """Fetch the active low setting from the dataset
        :param default: default value if the key is not found
        """
        if default is None:
            default = self.active_low()
        assert isinstance(default, bool)
        return bool(self.get_dataset_sys(self.ACTIVE_LOW_KEY, default))

    @host_only
    def store_sw_latency_mu(self, latency: np.int64) -> None:
        """Store the switch latency in the dataset
        :param latency: switch latency in machine units
        """
        assert isinstance(latency, int)
        self.set_dataset_sys(self.LATENCY_MU_KEY, latency)

    @host_only
    def store_sw_latency(self, latency: float) -> None:
        """Store the switch latency in the dataset
        :param latency: switch latency in seconds
        """
        assert isinstance(latency, (float, int))
        self.store_sw_latency_mu(self.core.seconds_to_mu(latency))

    @host_only
    def store_active_low(self, active_low: bool) -> None:
        """Store the active low setting in the dataset
        :param active_low: active low setting
        """
        assert isinstance(active_low, bool)
        self.set_dataset_sys(self.ACTIVE_LOW_KEY, active_low)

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

    @host_only
    def set_sw_latency_mu(self, latency: np.int64) -> None:
        """Set the switch latency
        Only set sw latency in the host so self._sw_latency_mu is kernel invariant
        :param latency: switch latency in machine units
        """
        assert isinstance(latency, int)
        self._sw_latency_mu = latency

    @host_only
    def set_sw_latency(self, latency: float) -> None:
        """Set the switch latency
        :param latency: switch latency in seconds
        """
        assert isinstance(latency, (float, int))
        self.set_sw_latency_mu(self.core.seconds_to_mu(latency))

    @host_only
    def _set_active_low(self, active_low: bool) -> None:
        """Set the active low setting
        :param active_low: active low setting
        """
        assert isinstance(active_low, bool)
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

        # Set output Sw
        new_state = state != self._active_low
        self._current_state = new_state
        self.set(new_state)

        if realtime:
            # Return RTIS clock to original time
            delay_mu(self._sw_latency_mu)

    @kernel
    def set(self, state: TBool):
        """Set SW output state without realtime compensation
        :param state: the state to set
        """
        self._sw.set_o(state)
