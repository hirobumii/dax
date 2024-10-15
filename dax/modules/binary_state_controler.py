import numpy as np
import typing

from dax.experiment import *
from dax.base.system import DaxHasSystem


class BinaryStateControllerBase(DaxHasSystem):
    """A Module for controlling systems that have binary 'On/Off' states
    Implements Symmetric and Asymmetric operations on/off/pulse
    _set_cb must have one argument of type bool
    _set_safety_cb must have one argument of type bool"""

    __CB_T = typing.Callable[[], None]  # Callback function type
    _set_cb: __CB_T
    _set_safety_cb: __CB_T
    _default_state = False
    _default_pulse_duration_mu: TInt64

    # System dataset keys
    DEFAULT_PULSE_DURATION_KEY = "default_pulse_duration"
    DEFAULT_STATE_KEY = "default_state"

    kernel_invariants = {"_set_cb", "_set_safety_cb", "_default_state", "_default_pulse_duration_mu"}

    def build(self, *, set_cb: __CB_T, set_safety_cb: __CB_T = None, default_state: bool = False, default_pulse_duration: float = 1 * ms, **kwargs):
        """
        :param set_cb: Callback function to set the state
        :param set_safety_cb: Callback function to set the state safely, if None set_cb is used
        :param default_state: Default state of the system
        :param default_pulse_duration: Default pulse duration in seconds
        """
        if set_safety_cb is None:
            set_safety_cb = set_cb
        assert isinstance(default_state, bool)
        assert isinstance(default_pulse_duration, float)
        assert callable(set_cb)
        assert callable(set_safety_cb)

        # Store build parameters
        self._set_cb = set_cb
        self._set_safety_cb = set_safety_cb
        self._set_default_state(default_state)
        self._set_default_pulse_duration(default_pulse_duration)

    @host_only
    def init(self) -> None:
        self._set_default_pulse_duration_mu(self.fetch_default_pulse_duration_mu())
        self._set_default_state(self.fetch_default_state())

        # Set current state variable to default state
        self._current_state: float = self._default_state

    @host_only
    def post_init(self):
        pass

    """Dataset functionality"""
    @host_only
    def fetch_default_state(self, default: bool = None) -> bool:
        """Fetch the default state from the dataset
        :param default: default value if the key is not found
        """
        if default is None:
            default = self.default_state()
        assert isinstance(default, bool)
        return self.get_dataset_sys(self.DEFAULT_STATE_KEY, default)

    @host_only
    def fetch_default_pulse_duration(self, default: float = None) -> float:
        """Fetch the default pulse duration from the dataset
        :param default: default value if the key is not found
        """
        if default is None:
            default = self.default_pulse_duration()
        assert isinstance(default, float)
        assert default > 0 * ms
        return self.get_dataset_sys(self.DEFAULT_PULSE_DURATION_KEY, default=default)

    @host_only
    def fetch_default_pulse_duration_mu(self, default_mu: int = 0) -> np.int64:
        if default_mu is None:
            default_mu = self.core.seconds_to_mu(1 * ms)
        assert isinstance(default_mu, int)
        assert default_mu > 0
        default = self.core.mu_to_seconds(default_mu)

        return self.core.seconds_to_mu(self.fetch_default_pulse_duration(default))

    @host_only
    def store_default_state(self, default_state: bool) -> None:
        """Store the default state in the dataset
        :param default_state: default state
        """
        assert isinstance(default_state, bool)
        self.set_dataset_sys(self.DEFAULT_STATE_KEY, default_state)

    @host_only
    def store_default_pulse_duration(self, default_pulse_duration: float) -> None:
        """Store the default pulse duration in the dataset
        :param default_pulse_duration: default pulse duration
        """
        assert isinstance(default_pulse_duration, float)
        assert default_pulse_duration > 0
        self.set_dataset_sys(self.DEFAULT_PULSE_DURATION_KEY, default_pulse_duration)

    @host_only
    def store_default_pulse_duration_mu(self, default_pulse_duration_mu: np.int64) -> None:
        """Store the default pulse duration in the dataset
        :param default_pulse_duration_mu: default pulse duration in machine units
        """
        assert isinstance(default_pulse_duration_mu, int)
        assert default_pulse_duration_mu > 0
        self.store_default_pulse_duration(self.core.mu_to_seconds(default_pulse_duration_mu))

    @portable
    def default_state(self) -> TBool:
        """Get the default state"""
        return self._default_state

    @portable
    def default_pulse_duration_mu(self) -> TInt64:
        """Get the default pulse duration"""
        return self._default_pulse_duration_mu

    @portable
    def default_pulse_duration(self) -> TFloat:
        """Get the default pulse duration"""
        return self.core.mu_to_seconds(self.get_default_pulse_duration_mu())

    @portable
    def current_state(self) -> TBool:
        return self._current_state

    @host_only
    def _set_default_state(self, default_state: bool) -> None:
        """Set the default state
        :param default_state: default state
        """
        assert isinstance(default_state, bool)
        self._default_state = default_state

    @host_only
    def _set_default_pulse_duration_mu(self, default_pulse_duration_mu: np.int64) -> None:
        """Set the default pulse duration in machine units
        :param default_pulse_duration_mu: default pulse duration in machine units
        """
        assert isinstance(default_pulse_duration_mu, int)
        assert default_pulse_duration_mu > 0
        self._default_pulse_duration_mu = default_pulse_duration_mu

    @host_only
    def _set_default_pulse_duration(self, default_pulse_duration: float) -> None:
        """Set the default pulse duration
        :param default_pulse_duration: default pulse duration
        """
        assert isinstance(default_pulse_duration, float)
        assert default_pulse_duration > 0
        self._set_default_pulse_duration_mu(self.core.seconds_to_mu(default_pulse_duration))

    """Module Functionality"""

    @kernel
    def reset(self):
        """Reset to default state"""
        self.set_state(state=self._default_state)

    @kernel
    def set_state(self, state: TBool):
        """Set state (asymmetric operation).
        :param state: State to set
        """
        self._set_cb(state)

    @kernel
    def set_state_safety(self, state: TBool):
        """Set state using safety function (asymmetric operation).
        :param state: State to set
        """
        self._set_safety_cb(state)

    @kernel
    def on(self):
        """Turn on (asymmetric operation)."""
        self.set_state(True)

    @kernel
    def off(self):
        """Turn off (asymmetric operation)."""
        self.set_state(False)

    @kernel
    def safety_off(self):
        """Turn off the system safely (add delay to avoid RTIO Underflow)"""
        self.core.break_realtime()
        self.set_state_safety(False)
        self.core.wait_until_mu(now_mu())

    @kernel
    def safety_on(self):
        """Turn on the system safely (add delay to avoid RTIO Underflow)"""
        self.core.break_realtime()
        self.set_state_safety(True)
        self.core.wait_until_mu(now_mu())

    @kernel
    def pulse_mu(self, duration: TInt64):
        """Pulse for a given period of time (symmetric operation).

        :param duration: The pulse duration in machine units
        """
        if duration <= 0:
            # Use default cooling time
            duration = self._default_pulse_duration_mu
        try:
            # Switch devices
            self.on()
            delay_mu(duration)
            self.off()
        except RTIOUnderflow:
            self.safety_off()
            raise

    @kernel
    def pulse(self, duration: TFloat = 0.0):
        """Pulse for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        """
        self.pulse_mu(self.core.seconds_to_mu(duration))


class BinaryStateController(BinaryStateControllerBase, DaxModule):
    pass


class BinaryStateControllerRealtime(BinaryStateControllerBase):
    """A Module for controlling systems that have binary 'On/Off' states and realtime compensation
    _set_cb must have two arguments of type bool and bool
    _set_safety_cb must have two arguments of type bool and bool
    """

    @kernel
    def reset(self, realtime: TBool = False):
        """Reset to default state
        :param realtime: :const:`True` to compensate for switch turnon latency
        """
        self.set_state(state=self._default_state, realtime=realtime)

    @kernel
    def set_state(self, state: TBool, realtime: TBool = False):
        """Set state (asymmetric operation).
        :param state: State to set
        :param realtime: :const:`True` to compensate for switch turnon latency
        """
        self._set_cb(state, realtime)

    @kernel
    def set_state_safety(self, state: TBool):
        """Set state using safety function (asymmetric operation).
        :param state: State to set
        """
        self._set_safety_cb(state, False)

    @kernel
    def on(self, realtime: TBool = False):
        """Turn on (asymmetric operation).
        :param realtime: :const:`True` to compensate for switch turnon latency
        """
        self.set_state(True, realtime=realtime)

    @kernel
    def off(self, realtime: TBool = False):
        """Turn off (asymmetric operation).
        :param realtime: :const:`True` to compensate for switch turnon latency
        """
        self.set_state(False, realtime=realtime)

    @kernel
    def pulse_mu(self, duration: TInt64, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).

        :param duration: The pulse duration in machine units, use default duration if <= 0
        :param realtime: :const:`True` to compensate for programming latencies
        """
        if duration <= 0:
            # Use default duration time
            duration = self._default_pulse_duration_mu
        try:
            # Switch devices
            self.on(realtime=realtime)
            delay_mu(duration)
            self.off(realtime=realtime)
        except RTIOUnderflow:
            self.safety_off()
            raise

    @kernel
    def pulse(self, duration: TFloat = 0.0, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        :param realtime: :const:`True` to compensate for programming latencies
        """
        self.pulse_mu(self.core.seconds_to_mu(duration), realtime=realtime)
