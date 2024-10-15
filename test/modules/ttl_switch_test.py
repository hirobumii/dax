import typing

from dax.experiment import *
from dax.modules.ttl_switch import TTLSwitchModule
import dax.sim.test_case


class _TestSystem(DaxSystem):
    SYS_ID = 'unittest_system'
    SYS_VER = 0
    CORE_LOG_KEY = None
    DAX_INFLUX_DB_KEY = None

    def build(self, **kwargs) -> None:  # type: ignore[override]
        super(_TestSystem, self).build()
        self.ttl_switch = TTLSwitchModule(self, 'ttl0', sw_key='ttl0', **kwargs)



class SwitchTestCase(dax.sim.test_case.PeekTestCase):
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
        self.sys = self.construct_env(_TestSystem, device_db=self._DEVICE_DB)

    # # def test_initial(self):
    # #     self.assert_laser_state(doppler=False, detect=False, eit=False)
    # def test_init(self):
    #     self.expect(self.dut._sw, 'state', self.dut._default_state)

    # def test_reset(self):
    #     self.expect(self.dut._sw, 'state', self.dut._default_state)
    #     self.dut.set(not self.dut._default_state)
    #     self.expect(self.dut._sw, 'state', not self.dut._default_state)
    #     self.dut.reset()
    #     self.expect(self.dut._sw, 'state', self.dut._default_state)

    # def test_set(self):
    #     self.dut.set(True)
    #     self.expect(self.dut._sw, 'state', True)
    #     self.dut.set(False)
    #     self.expect(self.dut._sw, 'state', False)
    #     self.dut.set(True)
    #     self.expect(self.dut._sw, 'state', True)

    # def test_safety_off(self):
    #     self.dut.set(True)
    #     self.expect(self.dut._sw, 'state', True)
    #     self.dut.safety_off()
    #     self.expect(self.dut._sw, 'state', False)
