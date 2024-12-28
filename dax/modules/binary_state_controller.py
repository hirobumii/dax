import numpy as np
import typing

from dax.experiment import *
from dax.base.system import DaxHasSystem

from dax.util.artiq import is_kernel


class BinaryStateControllerBase(DaxHasSystem):
    """A Module for controlling systems that have binary 'On/Off' states
    Implements Symmetric and Asymmetric operations on/off/pulse
    a `_set_cb` must be provided.
    This calback function is called to set the state of the system,
    and takes one argument of type `bool` which defines the state to set to"""
    __CB_T = typing.Callable[[bool, bool], None]  # Callback function type

    _set_cb: __CB_T
    _set_safety_cb: __CB_T
    _default_state = False
    _default_pulse_duration_mu: int

    _build_default_pulse_duration: float

    # System dataset keys
    DEFAULT_PULSE_DURATION_KEY = "default_pulse_duration"
    DEFAULT_STATE_KEY = "default_state"

    def build(self, *,  # type: ignore[override]
              set_cb: __CB_T,
              set_safety_cb: __CB_T = None,  # type: ignore[assignment]
              default_state: bool = False,
              default_pulse_duration: float = 1 * ms,
              **kwargs):
        """
        :param set_cb: Callback function to set the state
        :param set_safety_cb: Callback function to set the state safely, if None set_cb is used
        :param default_state: Default state of the system
        :param default_pulse_duration: Default pulse duration in seconds
        """

        assert isinstance(default_state, bool), f'expected bool, got {type(default_state)}'
        assert isinstance(default_pulse_duration, (float, int)), f'expected float, got {type(default_pulse_duration)}'
        assert is_kernel(set_cb), f'expected kernel, got {type(set_cb)}'
        assert default_pulse_duration >= 0 * ms, f'expected positive float, got {default_pulse_duration}'

        if set_safety_cb is None:
            set_safety_cb = set_cb
        assert callable(set_safety_cb), f'expected callable, got {type(set_safety_cb)}'
        assert callable(set_cb), f'expected callable, got {type(set_cb)}'

        # Store build parameters
        self._set_cb = set_cb  # type: ignore
        self._set_safety_cb = set_safety_cb  # type: ignore
        self._set_default_state(default_state)

        # store default pulse duration to member var because we don't have core.seconds_to_mu in build phase
        self._build_default_pulse_duration = default_pulse_duration

        self.update_kernel_invariants("_set_cb", "_set_safety_cb", "_default_state",
                                      "_default_pulse_duration_mu", "_build_default_pulse_duration")

    @host_only
    def init(self, force: bool = False, **kwargs) -> None:
        # Set default pulse duration using build parameter (unable to run this in build)
        self._set_default_pulse_duration(self._build_default_pulse_duration)

        # Fetch default values from dataset
        self._set_default_pulse_duration_mu(self.fetch_default_pulse_duration_mu())
        self._set_default_state(self.fetch_default_state())

        if force:
            self.init_kernel()

    @kernel
    def init_kernel(self):
        self.core.break_realtime()
        self.reset()

    @host_only
    def post_init(self):
        pass

    """Dataset functionality"""
    @host_only
    def fetch_default_state(self, default: bool = None) -> bool:  # type: ignore[assignment]
        """Fetch the default state from the dataset
        :param default: default value if the key is not found
        """
        if default is None:
            default = self.default_state()
        assert isinstance(default, bool), f'expected bool, got {type(default)}'
        return bool(self.get_dataset_sys(self.DEFAULT_STATE_KEY, default))

    @host_only
    def fetch_default_pulse_duration(self, default: float = None) -> float:  # type: ignore[assignment]
        """Fetch the default pulse duration from the dataset
        :param default: default value if the key is not found, if `None` the class default_pulse_duration is used
        """
        if default is None:
            default = self.default_pulse_duration()
        assert isinstance(default, float), f'expected float, got {type(default)}'
        assert default >= 0 * ms
        return float(self.get_dataset_sys(self.DEFAULT_PULSE_DURATION_KEY, default=default))

    @host_only
    def fetch_default_pulse_duration_mu(self, default_mu: int = None) -> np.int64:  # type: ignore[assignment]
        if default_mu is None:
            default_mu = self.default_pulse_duration_mu()
        assert isinstance(default_mu, (int, np.int64)), f'expected int, got {type(default_mu)}'
        assert default_mu >= 0
        default = self.core.mu_to_seconds(default_mu)

        return np.int64(self.core.seconds_to_mu(self.fetch_default_pulse_duration(default)))

    @host_only
    def store_default_state(self, default_state: bool) -> None:
        """Store the default state in the dataset
        :param default_state: default state
        """
        assert isinstance(default_state, bool), f'expected bool, got {type(default_state)}'
        self.set_dataset_sys(self.DEFAULT_STATE_KEY, default_state)

    @host_only
    def store_default_pulse_duration(self, default_pulse_duration: float) -> None:
        """Store the default pulse duration in the dataset
        :param default_pulse_duration: default pulse duration
        """
        assert isinstance(default_pulse_duration, (float)), f'expected float, got {type(default_pulse_duration)}'
        assert default_pulse_duration > 0 * ms, f'expected positive float, got {default_pulse_duration}'
        self.set_dataset_sys(self.DEFAULT_PULSE_DURATION_KEY, default_pulse_duration)

    @host_only
    def store_default_pulse_duration_mu(self, default_pulse_duration_mu: np.int64) -> None:
        """Store the default pulse duration in the dataset
        :param default_pulse_duration_mu: default pulse duration in machine units
        """
        assert isinstance(default_pulse_duration_mu, int), f'expected int, got {type(default_pulse_duration_mu)}'
        assert default_pulse_duration_mu > 0, f'expected positive int, got {default_pulse_duration_mu}'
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
        return self.core.mu_to_seconds(self.default_pulse_duration_mu())

    @host_only
    def _set_default_state(self, default_state: bool) -> None:
        """Set the default state
        :param default_state: default state
        """
        assert isinstance(default_state, bool), f'expected bool, got {type(default_state)}'
        self._default_state = default_state

    @host_only
    def _set_default_pulse_duration_mu(self, default_pulse_duration_mu: np.int64) -> None:
        """Set the default pulse duration in machine units
        :param default_pulse_duration_mu: default pulse duration in machine units
        """
        assert isinstance(default_pulse_duration_mu, (int, np.int64)
                          ), f'expected int, got {type(default_pulse_duration_mu)}'
        assert default_pulse_duration_mu > 0, f'expected positive int, got {default_pulse_duration_mu}'
        self._default_pulse_duration_mu = default_pulse_duration_mu

    @host_only
    def _set_default_pulse_duration(self, default_pulse_duration: float) -> None:
        """Set the default pulse duration
        :param default_pulse_duration: default pulse duration
        """
        assert isinstance(default_pulse_duration, float), f'expected float, got {type(default_pulse_duration)}'
        assert default_pulse_duration > 0 * ms, f'expected positive float, got {default_pulse_duration}'
        self._set_default_pulse_duration_mu(self.core.seconds_to_mu(default_pulse_duration))

    """Module Functionality"""

    @kernel
    def reset(self):
        """Reset to default state
        calls _set_cb with the default state
        """
        self.set_state(state=self._default_state)

    @kernel
    def set_state(self, state: TBool):
        """Set state (asymmetric operation).
        :param state: State to set
        calls _set_cb
        """
        self._set_cb(state)  # type: ignore

    @kernel
    def on(self):
        """Turn on (asymmetric operation).
        calls _set_cb with state=True
        """
        self.set_state(state=True)

    @kernel
    def off(self):
        """Turn off (asymmetric operation).
        calls _set_cb with state=False
        """
        self.set_state(state=False)

    @kernel
    def safety_set(self, state: TBool):
        """Set state using safety function (asymmetric operation).
        :param state: State to set
        calls _set_safety_cb
        """
        self._set_safety_cb(state=state)  # type: ignore

    @kernel
    def safety_off(self):
        """Turn off the system safely (add delay to avoid RTIO Underflow)
        calls _set_safety_cb with state=False
        """
        self.core.break_realtime()
        self.safety_set(state=False)
        self.core.wait_until_mu(now_mu())

    @kernel
    def safety_on(self):
        """Turn on the system safely (add delay to avoid RTIO Underflow)
        calls _set_safety_cb with state=True
        """
        self.core.break_realtime()
        self.safety_set(state=True)
        self.core.wait_until_mu(now_mu())

    @kernel
    def safety_reset(self):
        """Resets the system safely (add delay to avoid RTIO Underflow)
        calls _set_safety_cb with state=True
        """
        self.core.break_realtime()
        self.safety_set(state=self.default_state())
        self.core.wait_until_mu(now_mu())

    @kernel
    def pulse_on_mu(self, duration_mu: TInt64 = 0):
        """Pulse on for a given period of time (symmetric operation).
        :param duration_mu: The pulse duration in machine units, use default duration if <= 0
        calls _set_cb
        """
        self.pulse_mu(duration_mu, pulse_state=True)

    @kernel
    def pulse_on(self, duration: TFloat = 0.0):
        """Pulse on for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        calls _set_cb
        """
        self.pulse_on_mu(self.core.seconds_to_mu(duration))

    @kernel
    def pulse_off_mu(self, duration_mu: TInt64 = 0):
        """Pulse for a given period of time (symmetric operation).
        :param duration_mu: The pulse duration in machine units, use default duration if <= 0
        calls _set_cb
        """
        self.pulse_mu(duration_mu, pulse_state=False)

    @kernel
    def pulse_off(self, duration: TFloat = 0.0):
        """Pulse off for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        calls _set_cb
        """
        self.pulse_off_mu(self.core.seconds_to_mu(duration))

    @kernel
    def pulse_mu(self, duration_mu: TInt64 = 0, pulse_state: TBool = True):
        """Pulse for a given period of time (symmetric operation).
        :param duration_mu: The pulse duration in machine units, use default duration if <= 0
        :param pulse_state: The state to pulse to. Returns to the opposite state
        calls _set_cb
        """
        if duration_mu <= 0:
            # Use default pulse duration
            duration_mu = self._default_pulse_duration_mu
        try:
            # Switch devices
            self.set_state(pulse_state)
            delay_mu(duration_mu)
            self.set_state(not pulse_state)
        except RTIOUnderflow:
            self.safety_off()

    @kernel
    def pulse(self, duration: TFloat = 0.0, pulse_state: TBool = True):
        """Pulse for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        :param pulse_state: The state to pulse to. Returns to the opposite state
        """
        self.pulse_mu(self.core.seconds_to_mu(duration), pulse_state)


class BinaryStateControllerModule(BinaryStateControllerBase, DaxModule):
    pass


class BinaryStateControllerRealtimeBase(BinaryStateControllerBase):
    """A Module for controlling systems that have binary 'On/Off' states and realtime compensation
    Implements Symmetric and Asymmetric operations on/off/pulse
    a `_set_cb` must be provided.
    This calback function is called to set the state of the system,
    and takes two arguments
    1. bool: state to set
    2. bool: realtime compensation flag
    """
    __CB_T_REALTIME = typing.Callable[[bool, bool, bool], None]  # Callback function type
    _set_cb: __CB_T_REALTIME  # type: ignore[assignment]
    _set_safety_cb: __CB_T_REALTIME  # type: ignore[assignment]

    @kernel
    def reset(self, realtime: TBool = False):
        """Reset to default state
        :param realtime: :const:`True` to compensate for switch turnon latency
        calls _set_cb with the default state
        """
        self.set_state(state=self._default_state, realtime=realtime)

    @portable
    def set_state(self, state: TBool, realtime: TBool = False):
        """Set state (asymmetric operation).
        :param state: State to set
        :param realtime: :const:`True` to compensate for switch turnon latency
        calls _set_cb
        """
        self._set_cb(state, realtime)  # type: ignore

    @kernel
    def safety_set(self, state: TBool):
        """Set state using safety function (asymmetric operation).
        :param state: State to set
        calls _set_safety_cb
        """
        self._set_safety_cb(state, False)  # type: ignore

    @portable
    def on(self, realtime: TBool = False):
        """Turn on (asymmetric operation).
        :param realtime: :const:`True` to compensate for switch turnon latency
        calls _set_cb with state=True
        """
        self.set_state(True, realtime=realtime)

    @portable
    def off(self, realtime: TBool = False):
        """Turn off (asymmetric operation).
        :param realtime: :const:`True` to compensate for switch turnon latency
        calls _set_cb with state=False
        """
        self.set_state(False, realtime=realtime)

    @kernel
    def pulse_on_mu(self, duration_mu: TInt64 = 0, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).
        :param duration_mu: The pulse duration in machine units, use default duration if <= 0
        :param realtime: :const:`True` to compensate for programming
        calls _set_cb
        """
        self.pulse_mu(duration_mu, pulse_state=True, realtime=realtime)

    @kernel
    def pulse_on(self, duration: TFloat = 0.0, realtime: TBool = False):
        """Pulse on for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        :param realtime: :const:`True` to compensate for programming latencies
        calls _set_cb
        """
        self.pulse_on_mu(self.core.seconds_to_mu(duration), realtime=realtime)

    @kernel
    def pulse_off_mu(self, duration_mu: TInt64 = 0, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).

        :param duration_mu: The pulse duration in machine units, use default duration if <= 0
        :param realtime: :const:`True` to compensate for programming
        """
        self.pulse_mu(duration_mu, pulse_state=False, realtime=realtime)

    @kernel
    def pulse_off(self, duration: TFloat = 0.0, realtime: TBool = False):
        """Pulse off for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        :param realtime: :const:`True` to compensate for programming latencies
        calls _set_cb
        """
        self.pulse_off_mu(self.core.seconds_to_mu(duration), realtime=realtime)

    @kernel
    def pulse_mu(self, duration_mu: TInt64 = 0, pulse_state: TBool = True, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).

        :param duration: The pulse duration in machine units, use default duration if <= 0
        :param pulse_state: The state to pulse to. Returns to the opposite state
        :param realtime: :const:`True` to compensate for programming latencies
        """
        if duration_mu <= 0:
            # Use default duration time
            duration_mu = self._default_pulse_duration_mu
        try:
            # Switch devices
            self.set_state(pulse_state, realtime=realtime)
            delay_mu(duration_mu)
            self.set_state(not pulse_state, realtime=realtime)
        except RTIOUnderflow:
            self.safety_off()
            raise

    @kernel
    def pulse(self, duration: TFloat = 0.0, pulse_state: TBool = True, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).
        :param duration: The pulse duration, use default duration if <= 0
        :param pulse_state: The state to pulse to. Returns to the opposite state
        :param realtime: :const:`True` to compensate for programming latencies
        calls _set_cb
        """
        self.pulse_mu(self.core.seconds_to_mu(duration), pulse_state=pulse_state, realtime=realtime)


class BinaryStateControllerRealtimeModule(BinaryStateControllerRealtimeBase, DaxModule):
    pass
