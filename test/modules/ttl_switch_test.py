import typing

from dax.experiment import *
from dax.modules.ttl_switch import TTLSwitchModule, TTLSwitchBSCModule
import dax.sim.test_case

import numpy as np


class _TestSystem(DaxSystem):
    '''Test system for the TTL switch module.
    Creates a single TTLSwitchModule
    '''
    SYS_ID = 'unittest_system'
    SYS_VER = 0
    CORE_LOG_KEY = None
    DAX_INFLUX_DB_KEY = None

    def build(self, **kwargs) -> None:  # type: ignore[override]
        super(_TestSystem, self).build()
        self.ttl_switch = TTLSwitchModule(self, 'ttl0', sw_key='ttl0', **kwargs)


class SwitchTestCase(dax.sim.test_case.PeekTestCase):
    active_low = False
    latency_mu = 0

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
        'ttl0': {
            'type': 'local',
            'module': 'artiq.coredevice.ttl',
            'class': 'TTLOut'
        },
    }

    def setUp(self) -> None:
        build_kwargs = {'active_low': self.active_low, 'sw_latency_mu': self.latency_mu}
        self.sys = self.construct_env(_TestSystem, device_db=self._DEVICE_DB, build_kwargs=build_kwargs)

    def test_init(self):
        self.sys.ttl_switch.init()
        self.assertEqual(self.sys.ttl_switch.sw_latency_mu(), self.latency_mu)
        self.assertEqual(self.sys.ttl_switch.active_low(), self.active_low)

    def test_set_state(self):
        for state in [True, False]:
            self.sys.ttl_switch.set(state)
            self.expect(self.sys.ttl_switch._sw, 'state', state != self.active_low)
        self.assertEqual(self.sys.ttl_switch.current_state(), state != self.active_low)

    def test_set_realtime(self):
        for state in [True, False]:
            self.sys.ttl_switch.set_realtime(state)
            self.expect(self.sys.ttl_switch._sw, 'state', state != self.active_low)
        self.assertEqual(self.sys.ttl_switch.current_state(), state != self.active_low)

    def test_datasets(self):
        # sw latency_mu
        prev_latency_mu = self.latency_mu
        for latency_mu in np.random.randint(0, 100, 10):
            self.sys.ttl_switch.store_sw_latency_mu(latency_mu)
            self.assertAlmostEqual(self.sys.ttl_switch.fetch_sw_latency_mu(), latency_mu)
            self.assertEqual(self.sys.ttl_switch.sw_latency_mu(), prev_latency_mu)
            self.sys.ttl_switch.set_sw_latency_mu(latency_mu)
            self.assertEqual(self.sys.ttl_switch.sw_latency_mu(), latency_mu)
            prev_latency_mu = latency_mu

        # sw latency
        prev_latency = self.sys.ttl_switch.sw_latency()
        for latency in np.random.rand(0, 100, 10):
            self.sys.ttl_switch.store_sw_latency_mu(latency)
            self.assertEqual(self.sys.ttl_switch.fetch_sw_latency(), latency)
            self.assertAlmostEqual(self.sys.ttl_switch.sw_latency(), prev_latency)
            self.sys.ttl_switch.set_sw_latency_mu(latency)
            self.assertAlmostEqual(self.sys.ttl_switch.sw_latency(), latency_mu)
            prev_latency = latency_mu


class SwitchTestCaseActiveLow(SwitchTestCase):
    active_low = True


class _TestSystemBSC(DaxSystem):
    '''Test system for the TTL switch module.
    Creates a single TTLSwitchModule
    '''
    SYS_ID = 'unittest_system'
    SYS_VER = 0
    CORE_LOG_KEY = None
    DAX_INFLUX_DB_KEY = None

    def build(self, **kwargs) -> None:  # type: ignore[override]
        super(_TestSystemBSC, self).build()
        self.ttl_switch: TTLSwitchBSCModule = TTLSwitchBSCModule(self, 'ttl0', sw_key='ttl0', **kwargs)


class SwitchTestCaseBSC(SwitchTestCase):
    active_low = False
    latency_mu = 0

    def setUp(self) -> None:
        self.sys = self.construct_env(_TestSystemBSC,
                                      device_db=self._DEVICE_DB,
                                      active_low=self.active_low)  # type: ignore[assignment]

    def test_set_cb(self):
        # Check that the callback is set properly. The rest of the BSC logic is checked in the BSC test case
        for state in [True, False]:
            for realtime in [True, False]:
                self.sys.ttl_switch.set_state(state, realtime=realtime)
                self.expect(self.sys.ttl_switch._sw, 'state', state != self.active_low)
                self.assertEqual(self.sys.ttl_switch.current_state(), state != self.active_low)

    def test_set_safety(self):
        # Check that the safety logic is working properly
        for state in [True, False]:
            self.sys.ttl_switch.safety_set(state)
            self.expect(self.sys.ttl_switch._sw, 'state', state != self.active_low)
