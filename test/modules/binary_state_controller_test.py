import unittest
import numpy.random
import typing

from dax.experiment import *
from dax.base.exceptions import BuildError
from dax.modules.binary_state_controller import BinaryStateControllerModule as BinaryStateController
from dax.modules.binary_state_controller import BinaryStateControllerRealtimeModule as BinaryStateControllerRealtime
from dax.util.artiq import get_managers
import dax.sim.test_case

import artiq.coredevice.ttl


class _TestSystem(DaxSystem):
    SYS_ID = 'unittest_system'
    SYS_VER = 0
    CORE_LOG_KEY = None
    DAX_INFLUX_DB_KEY = None


class BSCBuildTestCaseModule(unittest.TestCase):
    '''Test different build options for the BinaryStateControllerModule'''

    def setUp(self) -> None:
        self.managers = get_managers()
        self.s = _TestSystem(self.managers)

    def tearDown(self) -> None:
        # Close managers
        self.managers.close()

    def _test_callback_decorators(self, *, cb, error):
        if error:
            # Expect error
            with self.assertRaises(BuildError):
                self._init_context(self.managers, set_cb=cb)
        else:
            # No error
            self._init_context(self.managers, set_cb=cb)

    def test_callback_decorators(self):
        for cb in [self._kernel_fn, self._portable_fn, self._host_only_fn, self._rpc_fn]:
            self._test_callback_decorators(cb=cb, error=not cb == self._kernel_fn)

    def _init_context(self, managers, *, module_name='bsc', **kwargs):
        BinaryStateController(_TestSystem(managers), module_name, **kwargs)

    @kernel
    def _kernel_fn(self):
        pass

    @portable
    def _portable_fn(self):
        pass

    @host_only
    def _host_only_fn(self):
        pass

    @rpc
    def _rpc_fn(self):
        pass


class BSCBuildRealtimeTestCase(BSCBuildTestCaseModule):
    def _init_context(self, managers, *, module_name='bsc', **kwargs):
        BinaryStateControllerRealtime(_TestSystem(managers), module_name, **kwargs)


class _TestSystemBSCModule(_TestSystem):
    state: TBool = False
    set_ctr: TInt32 = 0  # counts the number of times set_cb is called
    set_safety_ctr: TInt32 = 0  # counts the number of times set_safety_cb is called
    realtime_ctr: TInt32 = 0  # counts the number of times set_cb is called with realtime=True

    BSC = BinaryStateController

    def build(self,  # type: ignore[override]
              same_safety_state_cb: bool = None,  # type: ignore[assignment]
              default_state: bool = None,  # type: ignore[assignment]
              default_pulse_duration: bool = None) -> None:  # type: ignore[assignment]
        """Build a system with a binary state controller.
        :param same_safety_state: `True` set_safety_cb is set to set_cb. `False` set_safety_cb is set to set_safety_cb.
            `None` no args are passed
        :param default_state: Default state of the binary state controller, if `None` no param is passed
        :param default_pulse_duration: Default pulse duration of the binary state controller, if
            `None` no param is passed
        """

        super(_TestSystemBSCModule, self).build()
        kwargs = {}

        if default_state is not None:
            kwargs['default_state'] = default_state
        if default_pulse_duration is not None:
            kwargs['default_pulse_duration'] = default_pulse_duration
        if same_safety_state_cb is not None:
            if same_safety_state_cb:
                kwargs['set_safety_cb'] = self.set_cb  # type: ignore[assignment]
            else:
                kwargs['set_safety_cb'] = self.set_safety_cb  # type: ignore[assignment]
        self._build_bsc(**kwargs)
        self.ttl = self.get_device('TTL0', artiq.coredevice.ttl.TTLOut)

    @host_only
    def _build_bsc(self, **kwargs):
        self.bsc = self.BSC(self, 'binary_state_controller', set_cb=self.set_cb, **kwargs)

    @kernel
    def set_cb(self, state):
        self.state = state
        self.set_ctr += 1
        self.ttl.set_o(state)

    @kernel
    def set_safety_cb(self, state):
        self.state = state
        self.set_safety_ctr += 1
        self.ttl.set_o(state)


class BinaryStateControllerTestCaseModule(dax.sim.test_case.PeekTestCase):
    DEFAULT_STATE: bool = None  # type: ignore[assignment]
    DEFAULT_PULSE_DURATION: float = None  # type: ignore[assignment]
    SAME_SAFETY_CB: bool = None  # type: ignore[assignment]
    N_TESTS = 10
    TEST_SYSTEM = _TestSystemBSCModule

    seconds_almost_equal_n_digits = 8
    mu_almost_equal_n_digits = -1

    REALTIME_KWARGS: typing.Dict = {}

    state_ctr = 0
    safety_state_ctr = 0

    _DEVICE_DB: typing.Dict[str, typing.Any] = {
        'core': {
            'type': 'local',
            'module': 'artiq.coredevice.core',
            'class': 'Core',
            'arguments': {'host': None, 'ref_period': 1e-9}
        },
        'core_cache': {
            'type': 'local',
            'module': 'artiq.coredevice.cache',
            'class': 'CoreCache'
        },
        'core_dma': {
            'type': 'local',
            'module': 'artiq.coredevice.dma',
            'class': 'CoreDMA'
        },
        'TTL0': {
            'type': 'local',
            'module': 'artiq.coredevice.ttl',
            'class': 'TTLOut'
        },
    }

    def setUp(self) -> None:
        self.managers = get_managers()
        build_kwargs = {'default_state': self.DEFAULT_STATE,
                        'default_pulse_duration': self.DEFAULT_PULSE_DURATION,
                        'same_safety_state_cb': self.SAME_SAFETY_CB}
        self.s = self.construct_env(self.TEST_SYSTEM, device_db=self._DEVICE_DB, build_kwargs=build_kwargs)
        if self.DEFAULT_STATE is None:
            self.DEFAULT_STATE = False
        if self.DEFAULT_PULSE_DURATION is None:
            self.DEFAULT_PULSE_DURATION = 1 * ms
        if self.SAME_SAFETY_CB is None:
            self.SAME_SAFETY_CB = True

        self.COUNT_REALTIME = self.REALTIME_KWARGS.get('realtime', False)

        self.bsc = self.s.bsc

    def tearDown(self) -> None:
        # Close managers
        self.managers.close()

    def assert_realtime_counter(self, expect) -> None:
        self.assertEqual(self.s.realtime_ctr, expect if self.COUNT_REALTIME else 0, 'Realtime counter not correct')

    def test_init(self) -> None:
        self.assertEqual(self.s.set_ctr, 0, 'Initial set counter is not 0')
        self.expect(self.s.ttl, 'state', 'x')
        self.s.dax_init()
        self.expect(self.s.ttl, 'state', 'x')
        self.bsc.init_kernel()
        self.expect(self.s.ttl, 'state', self.DEFAULT_STATE)

    def reset_counters(self) -> None:
        self.s.set_ctr = 0
        self.s.set_safety_ctr = 0
        self.s.realtime_ctr = 0
        self.state_ctr = 0
        self.safety_state_ctr = 0

    def test_datasets_initial(self) -> None:
        self.s.dax_init()
        self.assertEqual(self.bsc.fetch_default_state(), self.DEFAULT_STATE,
                         'Default state dataset not set')
        self.assertEqual(self.bsc.default_state(), self.DEFAULT_STATE,
                         'Default state member not set')
        self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration(), self.DEFAULT_PULSE_DURATION,
                               self.seconds_almost_equal_n_digits,
                               'Default pulse duration dataset not set')
        self.assertAlmostEqual(self.bsc.default_pulse_duration(), self.DEFAULT_PULSE_DURATION,
                               self.seconds_almost_equal_n_digits,
                               'Default pulse duration member not set')
        self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration_mu(), self.s.core.seconds_to_mu(
            self.DEFAULT_PULSE_DURATION), self.mu_almost_equal_n_digits,
            'Default pulse duration_mu dataset not set')
        self.assertAlmostEqual(self.bsc.default_pulse_duration_mu(), self.s.core.seconds_to_mu(
            self.DEFAULT_PULSE_DURATION), self.mu_almost_equal_n_digits,
            'Default pulse duration_mu member not set')

    def test_update_datasets(self) -> None:
        self.s.dax_init()
        # default state
        for state in (True, False):
            prev_default_state = self.bsc.default_state()
            self.bsc.store_default_state(state)
            self.assertEqual(self.bsc.fetch_default_state(), state,
                             'Default state dataset not set')
            self.assertEqual(self.bsc.default_state(), prev_default_state,
                             'Default state member set by dataset store')
            self.s.dax_init()
            self.assertEqual(self.bsc.fetch_default_state(), state,
                             'Default state dataset not set')
            self.assertEqual(self.bsc.default_state(), state,
                             'Default state member not set after init')

        # default pulse duration
        for pulse_duration in [numpy.random.uniform(10 * us, 1 * s) for _ in range(self.N_TESTS)]:
            prev_default_pulse_duration = self.bsc.default_pulse_duration()
            self.bsc.store_default_pulse_duration(pulse_duration)
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration(), pulse_duration,
                                   self.seconds_almost_equal_n_digits,
                                   'Default pulse duration dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration(), prev_default_pulse_duration,
                                   self.seconds_almost_equal_n_digits,
                                   'Default pulse duration member set by dataset store')
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration_mu(), self.s.core.seconds_to_mu(
                pulse_duration), self.mu_almost_equal_n_digits,
                'Default pulse duration_mu dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration_mu(), self.s.core.seconds_to_mu(
                prev_default_pulse_duration), self.mu_almost_equal_n_digits,
                'Default pulse duration_mu member set by dataset store')
            self.s.dax_init()
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration(), pulse_duration,
                                   self.seconds_almost_equal_n_digits,
                                   'Default pulse duration dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration(), pulse_duration,
                                   self.seconds_almost_equal_n_digits,
                                   'Default pulse duration member not set after init')
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration_mu(), self.s.core.seconds_to_mu(
                pulse_duration), self.mu_almost_equal_n_digits,
                'Default pulse duration_mu dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration_mu(), self.s.core.seconds_to_mu(
                pulse_duration), self.mu_almost_equal_n_digits,
                'Default pulse duration_mu member not set after init')

        # default pulse duration_mu
        for pulse_duration_mu in [numpy.random.uniform(1, 999999999) for _ in range(self.N_TESTS)]:
            pulse_duration = int(pulse_duration_mu)
            prev_default_pulse_duration = self.bsc.default_pulse_duration_mu()
            self.bsc.store_default_pulse_duration_mu(pulse_duration)
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration(), self.s.core.mu_to_seconds(
                pulse_duration), self.seconds_almost_equal_n_digits,
                'Default pulse duration dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration(), self.s.core.mu_to_seconds(
                prev_default_pulse_duration), self.seconds_almost_equal_n_digits,
                'Default pulse duration member set by dataset store')
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration_mu(), pulse_duration,
                                   self.mu_almost_equal_n_digits,
                                   'Default pulse duration_mu dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration_mu(), prev_default_pulse_duration,
                                   self.mu_almost_equal_n_digits,
                                   'Default pulse duration_mu member set by dataset store')
            self.s.dax_init()
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration(), self.s.core.mu_to_seconds(
                pulse_duration), self.seconds_almost_equal_n_digits,
                'Default pulse duration dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration(), self.s.core.mu_to_seconds(
                pulse_duration), self.seconds_almost_equal_n_digits,
                'Default pulse duration member not set after init')
            self.assertAlmostEqual(self.bsc.fetch_default_pulse_duration_mu(), pulse_duration,
                                   self.mu_almost_equal_n_digits,
                                   'Default pulse duration_mu dataset not set')
            self.assertAlmostEqual(self.bsc.default_pulse_duration_mu(), pulse_duration,
                                   self.mu_almost_equal_n_digits,
                                   'Default pulse duration_mu member not set after init')

        # check assertions
        with self.assertRaises(AssertionError):
            self.bsc.store_default_pulse_duration(1)
        with self.assertRaises(AssertionError):
            self.bsc.store_default_pulse_duration(0)
        with self.assertRaises(AssertionError):
            self.bsc.store_default_pulse_duration_mu(1.0)
        with self.assertRaises(AssertionError):
            self.bsc.store_default_pulse_duration_mu(0)

    def _test_set_base(self, set_function, state, set_function_kwargs={}) -> None:
        # Call the set_function, check the ttl state and the set counter
        self.reset_counters()
        set_function(**set_function_kwargs, **self.REALTIME_KWARGS)
        self.state_ctr += 1
        self.expect(self.s.ttl, 'state', state)
        self.assertEqual(self.s.set_ctr, self.state_ctr, 'Set counter not incremented')
        self.assertEqual(self.s.set_safety_ctr, 0, 'Safety set counter incremented')
        self.assert_realtime_counter(self.state_ctr)

    def test_set(self) -> None:
        for state in (True, False):
            self._test_set_base(self.bsc.set_state, state, {'state': state})

    def test_on(self) -> None:
        self._test_set_base(self.bsc.on, True)

    def test_off(self) -> None:
        self._test_set_base(self.bsc.off, False)

    def _test_safety_base(self, safety_function, safety_state, safety_func_kwargs={}) -> None:
        # Call the safety_function, check the ttl state and the set counter
        # Test twice, once for when the state is already on, and once for when the state is already off
        self.reset_counters()
        for state in (True, False):
            # Set the state and check the initial
            self.bsc.set_state(state, **self.REALTIME_KWARGS)
            self.state_ctr += 1
            self.expect(self.s.ttl, 'state', state)
            self.assert_realtime_counter(self.state_ctr)
            if self.SAME_SAFETY_CB:
                self.assertEqual(self.s.set_ctr, self.state_ctr + self.safety_state_ctr, 'Set counter not incremented')
                self.assertEqual(self.s.set_safety_ctr, 0, 'Safety set counter incremented')
            else:
                self.assertEqual(self.s.set_ctr, self.state_ctr, 'Set counter not incremented')
                self.assertEqual(self.s.set_safety_ctr, self.safety_state_ctr, 'Safety set counter incremented')

            # call the safety function and check the conditions
            safety_function(**safety_func_kwargs)
            self.safety_state_ctr += 1
            self.expect(self.s.ttl, 'state', safety_state)
            self.assert_realtime_counter(self.state_ctr)
            if self.SAME_SAFETY_CB:
                self.assertEqual(self.s.set_ctr, self.state_ctr + self.safety_state_ctr, 'Set counter not incremented')
                self.assertEqual(self.s.set_safety_ctr, 0, 'Safety set counter incremented')
            else:
                self.assertEqual(self.s.set_ctr, self.state_ctr, 'Set counter not incremented')
                self.assertEqual(self.s.set_safety_ctr, self.safety_state_ctr, 'Safety set counter incremented')

    def test_safety_set(self) -> None:
        # Safety Set
        for state in (True, False):
            self._test_safety_base(self.bsc.safety_set, state, {'state': state})

    def test_safety_off(self) -> None:
        self._test_safety_base(self.bsc.safety_off, False)

    def test_safety_on(self) -> None:
        self._test_safety_base(self.bsc.safety_on, True)

    def test_safety_reset(self) -> None:
        self._test_safety_base(self.bsc.safety_reset, self.DEFAULT_STATE)

    def _test_pulse_base(self, pulse_function, pulse_on_state, pulse_kwargs={}) -> None:
        # Call the pulse_function, check the ttl state and the set counter
        self.reset_counters()
        for duration in [numpy.random.uniform(10 * ns, 1 * s) for _ in range(self.N_TESTS)]:
            self.bsc.set_state(not pulse_on_state, **self.REALTIME_KWARGS)
            self.state_ctr += 1
            with parallel:
                pulse_function(duration=duration, **pulse_kwargs, **self.REALTIME_KWARGS)
                self.state_ctr += 2
                with sequential:
                    self.expect(self.s.ttl, 'state', pulse_on_state)
                    delay(duration - (1 * ns))
                    self.expect(self.s.ttl, 'state', pulse_on_state)
                    delay(1 * ns)
                    self.expect(self.s.ttl, 'state', not pulse_on_state)
            self.assert_realtime_counter(self.s.set_ctr)

    def test_pulse_on(self) -> None:
        self._test_pulse_base(self.bsc.pulse_on, True)

    def test_pulse_off(self) -> None:
        self._test_pulse_base(self.bsc.pulse_off, False)

    def test_pulse_set_default(self) -> None:
        self._test_pulse_base(self.bsc.pulse, True)

    def test_pulse_set_true(self) -> None:
        self._test_pulse_base(self.bsc.pulse, True, {'pulse_state': True})

    def test_pulse_set_false(self) -> None:
        self._test_pulse_base(self.bsc.pulse, False, {'pulse_state': False})

    def _test_pulse_mu_base(self, pulse_function, pulse_on_state, pulse_kwargs={}) -> None:
        # Call the pulse_function, check the ttl state and the set counter
        self.reset_counters()
        for duration_mu in [int(numpy.random.uniform(1, 999999999)) for _ in range(self.N_TESTS)]:
            self.bsc.set_state(not pulse_on_state, **self.REALTIME_KWARGS)
            with parallel:
                pulse_function(duration_mu=duration_mu, **pulse_kwargs, **self.REALTIME_KWARGS)
                with sequential:
                    self.expect(self.s.ttl, 'state', pulse_on_state)
                    delay_mu(duration_mu - 1)
                    self.expect(self.s.ttl, 'state', pulse_on_state)
                    delay_mu(1)
                    self.expect(self.s.ttl, 'state', not pulse_on_state)
            self.assert_realtime_counter(self.s.set_ctr)

    def test_pulse_on_mu(self) -> None:
        self._test_pulse_mu_base(self.bsc.pulse_on_mu, True)

    def test_pulse_off_mu(self) -> None:
        self._test_pulse_mu_base(self.bsc.pulse_off_mu, False)

    def test_pulse_set_default_mu(self) -> None:
        self._test_pulse_mu_base(self.bsc.pulse_mu, True)

    def test_pulse_set_true_mu(self) -> None:
        self._test_pulse_mu_base(self.bsc.pulse_mu, True, {'pulse_state': True})

    def test_pulse_set_false_mu(self) -> None:
        self._test_pulse_mu_base(self.bsc.pulse_mu, False, {'pulse_state': False})

    def test_all(self) -> None:
        # call a random permutation of the test functions
        test_functions = [self.test_update_datasets,
                          self.test_set,
                          self.test_on,
                          self.test_off,
                          self.test_safety_set,
                          self.test_safety_off,
                          self.test_safety_on,
                          self.test_pulse_on,
                          self.test_pulse_off,
                          self.test_pulse_set_default,
                          self.test_pulse_set_true,
                          self.test_pulse_set_false,
                          self.test_pulse_on_mu,
                          self.test_pulse_off_mu,
                          self.test_pulse_set_default_mu,
                          self.test_pulse_set_true_mu,
                          self.test_pulse_set_false_mu]
        for _ in range(2):
            for rand in numpy.random.permutation(test_functions):  # type: ignore
                rand()


class BinaryStateControllerDefaultTrueTestCase(BinaryStateControllerTestCaseModule):
    DEFAULT_STATE: bool = True


class BinaryStateControllerDefaultFalseTestCase(BinaryStateControllerTestCaseModule):
    DEFAULT_STATE: bool = False


class BinaryStateControllerSameSafetyTrueTestCase(BinaryStateControllerTestCaseModule):
    SAME_SAFETY_CB: bool = True


class BinaryStateControllerSameSafetyFalseTestCase(BinaryStateControllerTestCaseModule):
    SAME_SAFETY_CB: bool = False


class BinaryStateControllerDefaulDurationTestCase(BinaryStateControllerTestCaseModule):
    DEFAULT_PULSE_DURATION: float = 10 * ms


class _TestSystemBSCRealtimeModule(_TestSystemBSCModule):
    BSC = BinaryStateControllerRealtime  # type: ignore[assignment]

    @kernel
    def set_cb(self, state, realtime):
        self.state = state
        self.set_ctr += 1
        self.ttl.set_o(state)
        if realtime:
            self.realtime_ctr += 1

    @kernel
    def set_safety_cb(self, state, realtime):
        self.state = state
        self.set_safety_ctr += 1
        self.ttl.set_o(state)


class BinaryStateControllerRealtimeTestCase(BinaryStateControllerTestCaseModule):
    TEST_SYSTEM = _TestSystemBSCRealtimeModule


class BinaryStateControllerRealtimeFalseTestCase(BinaryStateControllerTestCaseModule):
    TEST_SYSTEM = _TestSystemBSCRealtimeModule
    REALTIME_KWARGS = {'realtime': False}


class BinaryStateControllerRealtimeTrueTestCase(BinaryStateControllerTestCaseModule):
    TEST_SYSTEM = _TestSystemBSCRealtimeModule
    REALTIME_KWARGS = {'realtime': True}
