import numpy as np
import typing

from dax.experiment import *
from dax.base.system import DaxHasSystem

from dax.util.artiq import is_kernel


__all__ = ['BinaryStateControllerBase',
           'BinaryStateControllerModule',
           'BinaryStateControllerRealtimeBase',
           'BinaryStateControllerRealtimeModule']


class BinaryStateControllerBase(DaxHasSystem):
    """A module for controlling systems that have binary 'on/off' states.

    Implements symmetric and asymmetric on/off/pulse operations.
    A :func:`_set_cb` function must be provided.
    This callback function is called to set the state of the system,
    and takes one argument of type :const:`bool` which defines the state to set.
    """
    __CB_T = typing.Callable[[bool, bool], None]  # Callback function type

    # System dataset keys
    DEFAULT_PULSE_DURATION_KEY: typing.ClassVar[str] = "default_pulse_duration"
    DEFAULT_STATE_KEY: typing.ClassVar[str] = "default_state"

    # Properties
    kernel_invariants = {'default_state', 'default_pulse_duration', 'default_pulse_duration_mu'}

    def build(self, *,  # type: ignore[override]
              set_cb: __CB_T,
              set_safety_cb: typing.Optional[__CB_T] = None,
              default_state: bool = False,
              default_pulse_duration: float = 1 * ms,
              **kwargs) -> None:
        """
        :param set_cb: Callback function to set the state
        :param set_safety_cb: Callback function to set the state safely, if :const:`None` ``set_cb`` is used
        :param default_state: Default state of the system
        :param default_pulse_duration: Default pulse duration in seconds
        """

        assert isinstance(default_state, bool), f'expected bool, got {type(default_state)}'
        assert isinstance(default_pulse_duration, (float, int)), f'expected float, got {type(default_pulse_duration)}'
        assert default_pulse_duration >= 0 * ms, f'expected positive float, got {default_pulse_duration}'
        assert is_kernel(set_cb), 'set_cb must be a kernel function'
        assert set_safety_cb is None or is_kernel(set_safety_cb), 'set_safety_cb must be a kernel function or None'

        if set_safety_cb is None:
            set_safety_cb = set_cb
        assert callable(set_safety_cb), f'expected callable, got {type(set_safety_cb)}'
        assert callable(set_cb), f'expected callable, got {type(set_cb)}'

        # Store build parameters
        self._set_cb: self.__CB_T = set_cb  # type: ignore[name-defined]
        self._set_safety_cb: self.__CB_T = set_safety_cb  # type: ignore[name-defined]
        self._default_state: bool = default_state
        self._default_pulse_duration: float = default_pulse_duration

        self.update_kernel_invariants("_set_cb", "_set_safety_cb", "_default_state", "_default_pulse_duration")

    @host_only
    def init(self, *, force: bool = False) -> None:
        """Initialize the module"""
        # Fetch default values from dataset
        self._default_pulse_duration = self.get_default_pulse_duration()
        self._default_pulse_duration_mu: np.int64 = self.core.seconds_to_mu(self._default_pulse_duration)
        self._default_state = self.get_default_state()

        self.update_kernel_invariants("_default_pulse_duration_mu")

        if force:
            self.init_kernel()

    @kernel
    def init_kernel(self):
        self.core.reset()
        self.reset()
        self.core.wait_until_mu(now_mu())

    @host_only
    def post_init(self) -> None:
        pass

    """Dataset functionality"""
    @host_only
    def get_default_state(self) -> bool:
        """Get the default state from the dataset

        Safe to call during :func: `build`.

        :return: The stored default state or the default
        """
        state: bool  # Helps the type checker
        state = self.get_dataset_sys(self.DEFAULT_STATE_KEY, fallback=self._default_state)
        return state

    @host_only
    def get_default_pulse_duration(self) -> float:
        """Get the default pulse duration from the dataset

        Safe to call during :func: `build`.

        :return: The stored default pulse duration or the default
        """
        duration: float  # Helps the type checker
        duration = self.get_dataset_sys(self.DEFAULT_PULSE_DURATION_KEY, fallback=self.default_pulse_duration)
        return duration

    @host_only
    def update_default_state(self, default_state: bool) -> None:
        """Update default state in the dataset

        :param default_state: default state
        """
        assert isinstance(default_state, bool), f'expected bool, got {type(default_state)}'
        self._default_state = default_state
        self.set_dataset_sys(self.DEFAULT_STATE_KEY, default_state)

    @host_only
    def update_default_pulse_duration(self, default_pulse_duration: float) -> None:
        """Update default pulse duration in the dataset

        :param default_pulse_duration: default pulse duration
        """
        assert isinstance(default_pulse_duration, (float)), f'expected float, got {type(default_pulse_duration)}'
        assert default_pulse_duration > 0 * ms, f'expected positive float, got {default_pulse_duration}'
        self._default_pulse_duration = default_pulse_duration
        self.set_dataset_sys(self.DEFAULT_PULSE_DURATION_KEY, default_pulse_duration)

    @property
    def default_state(self) -> TBool:
        """Get the default state"""
        return self._default_state

    @property
    def default_pulse_duration(self) -> TFloat:
        """Get the default pulse duration"""
        return self._default_pulse_duration

    @property
    def default_pulse_duration_mu(self) -> TInt64:
        """Get the default pulse duration"""
        return self.core.seconds_to_mu(self.default_pulse_duration)

    """Module Functionality"""

    @kernel
    def reset(self):
        """Reset to default state

        calls ``_set_cb`` with the default state
        """
        self.set_state(state=self._default_state)

    @kernel
    def set_state(self, state: TBool):
        """Set state to a given value (asymmetric operation).

        :param state: State to set
        calls ``_set_cb``
        """
        self._set_cb(state)

    @kernel
    def on(self):
        """Turn on (asymmetric operation).

        calls ``_set_cb`` with state=:const:`True`
        """
        self.set_state(state=True)

    @kernel
    def off(self):
        """Turn off (asymmetric operation).

        calls ``_set_cb`` with state=:const:`False`
        """
        self.set_state(state=False)

    @kernel
    def safety_set(self, state: TBool):
        """Set state using safety function (asymmetric operation).

        :param state: State to set
        calls ``_set_safety_cb``
        """
        self._set_safety_cb(state=state)

    @kernel
    def safety_off(self):
        """Turn off the system safely (add delay to avoid RTIO Underflow).

        calls ``_set_safety_cb`` with state=False
        """
        self.core.break_realtime()
        self.safety_set(state=False)
        self.core.wait_until_mu(now_mu())

    @kernel
    def safety_on(self):
        """Turn on the system safely (add delay to avoid RTIO Underflow).

        calls ``_set_safety_cb`` with state=:const:`True`
        """
        self.core.break_realtime()
        self.safety_set(state=True)
        self.core.wait_until_mu(now_mu())

    @kernel
    def safety_reset(self):
        """Resets the system safely (add delay to avoid RTIO Underflow).

        calls ``_set_safety_cb`` with state=:const:`True`
        """
        self.core.break_realtime()
        self.safety_set(state=self.default_state)
        self.core.wait_until_mu(now_mu())

    @kernel
    def pulse_on_mu(self, duration_mu: TInt64 = 0):
        """Pulse on for a given period of time (symmetric operation).

        :param duration_mu: The pulse duration in machine units, use default duration if <= :const:0
        calls ``_set_cb``
        """
        self.pulse_mu(duration_mu, pulse_state=True)

    @kernel
    def pulse_on(self, duration: TFloat = 0.0):
        """Pulse on for a given period of time (symmetric operation).

        :param duration: The pulse duration, use default duration if <= :const:0
        calls ``_set_cb``
        """
        self.pulse_on_mu(self.core.seconds_to_mu(duration))

    @kernel
    def pulse_off_mu(self, duration_mu: TInt64 = 0):
        """Pulse for a given period of time (symmetric operation).

        :param duration_mu: The pulse duration in machine units, use default duration if <= :const:0
        calls ``_set_cb``
        """
        self.pulse_mu(duration_mu, pulse_state=False)

    @kernel
    def pulse_off(self, duration: TFloat = 0.0):
        """Pulse off for a given period of time (symmetric operation).

        :param duration: The pulse duration, use default duration if <= :const:0
        calls ``_set_cb``
        """
        self.pulse_off_mu(self.core.seconds_to_mu(duration))

    @kernel
    def pulse_mu(self, duration_mu: TInt64 = 0, pulse_state: TBool = True):
        """Pulse for a given period of time (symmetric operation).

        :param duration_mu: The pulse duration in machine units, use default duration if <= :const:0
        :param pulse_state: The state to pulse to. Returns to the opposite state
        calls ``_set_cb``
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

        :param duration: The pulse duration, use default duration if <= :const:0
        :param pulse_state: The state to pulse to. Returns to the opposite state
        """
        self.pulse_mu(self.core.seconds_to_mu(duration), pulse_state)


class BinaryStateControllerModule(BinaryStateControllerBase, DaxModule):
    pass


class BinaryStateControllerRealtimeBase(BinaryStateControllerBase):
    """A Module for controlling systems that have binary 'on/off' states and realtime compensation.

    Implements symmetric and asymmetric operations on/off/pulse operations.
    a :func: `_set_cb` function must be provided.
    This callback function is called to set the state of the system,
    and takes two arguments:
    1. :const:`bool` state to set
    2. :const:`bool` realtime compensation flag
    """
    __CB_T_REALTIME = typing.Callable[[bool, bool, bool], None]  # Callback function type
    _set_cb: __CB_T_REALTIME
    _set_safety_cb: __CB_T_REALTIME

    @kernel
    def reset(self, realtime: TBool = False):
        """Reset to default state.

        :param realtime: :const:`True` to compensate for switch turnon latency
        calls ``_set_cb`` with the default state
        """
        self.set_state(state=self._default_state, realtime=realtime)

    @portable
    def set_state(self, state: TBool, realtime: TBool = False):
        """Set state (asymmetric operation).

        :param state: State to set
        :param realtime: :const:`True` to compensate for switch turnon latency
        calls ``_set_cb``
        """
        self._set_cb(state, realtime)  # type: ignore

    @kernel
    def safety_set(self, state: TBool):
        """Set state using safety function (asymmetric operation).

        :param state: State to set
        calls ``_set_safety_cb``
        """
        self._set_safety_cb(state, False)  # type: ignore

    @portable
    def on(self, realtime: TBool = False):
        """Turn on (asymmetric operation).

        :param realtime: :const:`True` to compensate for switch turnon latency
        calls ``_set_cb`` with state=:const:`True`
        """
        self.set_state(True, realtime=realtime)

    @portable
    def off(self, realtime: TBool = False):
        """Turn off (asymmetric operation).

        :param realtime: :const:`True` to compensate for switch turnon latency
        calls ``_set_cb`` with state=False
        """
        self.set_state(False, realtime=realtime)

    @kernel
    def pulse_on_mu(self, duration_mu: TInt64 = 0, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).

        :param duration_mu: The pulse duration in machine units, use default duration if <= :const:0
        :param realtime: :const:`True` to compensate for programming
        calls ``_set_cb``
        """
        self.pulse_mu(duration_mu, pulse_state=True, realtime=realtime)

    @kernel
    def pulse_on(self, duration: TFloat = 0.0, realtime: TBool = False):
        """Pulse on for a given period of time (symmetric operation).

        :param duration: The pulse duration, use default duration if <= :const:0
        :param realtime: :const:`True` to compensate for programming latencies
        calls ``_set_cb``
        """
        self.pulse_on_mu(self.core.seconds_to_mu(duration), realtime=realtime)

    @kernel
    def pulse_off_mu(self, duration_mu: TInt64 = 0, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).

        :param duration_mu: The pulse duration in machine units, use default duration if <= :const:0
        :param realtime: :const:`True` to compensate for programming
        """
        self.pulse_mu(duration_mu, pulse_state=False, realtime=realtime)

    @kernel
    def pulse_off(self, duration: TFloat = 0.0, realtime: TBool = False):
        """Pulse off for a given period of time (symmetric operation).

        :param duration: The pulse duration, use default duration if <= :const:0
        :param realtime: :const:`True` to compensate for programming latencies
        calls ``_set_cb``
        """
        self.pulse_off_mu(self.core.seconds_to_mu(duration), realtime=realtime)

    @kernel
    def pulse_mu(self, duration_mu: TInt64 = 0, pulse_state: TBool = True, realtime: TBool = False):
        """Pulse for a given period of time (symmetric operation).

        :param duration: The pulse duration in machine units, use default duration if <= :const:0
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
        :param duration: The pulse duration, use default duration if <= :const:0
        :param pulse_state: The state to pulse to. Returns to the opposite state
        :param realtime: :const:`True` to compensate for programming latencies
        calls ``_set_cb``
        """
        self.pulse_mu(self.core.seconds_to_mu(duration), pulse_state=pulse_state, realtime=realtime)


class BinaryStateControllerRealtimeModule(BinaryStateControllerRealtimeBase, DaxModule):
    pass
