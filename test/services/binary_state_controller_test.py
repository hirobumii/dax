from dax.experiment import *
from dax.services.binary_state_controller import BinaryStateControllerService as BinaryStateController
from dax.services.binary_state_controller import BinaryStateControllerRealtimeService as BinaryStateControllerRealtime


from test.modules.binary_state_controller_test import (_TestSystem,
                                                       BSCBuildTestCaseModule,
                                                       _TestSystemBSCModule,
                                                       BinaryStateControllerTestCaseModule,
                                                       _TestSystemBSCRealtimeModule)


class BSCBuildTestCaseService(BSCBuildTestCaseModule):

    def _init_context(self, managers, **kwargs):
        BinaryStateControllerTestService(_TestSystem(managers), **kwargs)


class BSCBuildRealtimeTestCase(BSCBuildTestCaseService):
    def _init_context(self, managers, **kwargs):
        BinaryStateControllerRealtimeTestService(_TestSystem(managers), **kwargs)


class BinaryStateControllerTestService(BinaryStateController):
    SERVICE_NAME = 'binary_state_controller_service'


class _TestSystemBSCService(_TestSystemBSCModule):
    BSC = BinaryStateControllerTestService  # type: ignore[assignment]

    def _build_bsc(self, **kwargs):
        self.bsc = self.BSC(self, set_cb=self.set_cb, **kwargs)


class BinaryStateControllerTestCaseService(BinaryStateControllerTestCaseModule):
    TEST_SYSTEM = _TestSystemBSCService


class BinaryStateControllerDefaultTrueTestCase(BinaryStateControllerTestCaseService):
    DEFAULT_STATE: bool = True


class BinaryStateControllerDefaultFalseTestCase(BinaryStateControllerTestCaseService):
    DEFAULT_STATE: bool = False


class BinaryStateControllerSameSafetyTrueTestCase(BinaryStateControllerTestCaseService):
    SAME_SAFETY_CB: bool = True


class BinaryStateControllerSameSafetyFalseTestCase(BinaryStateControllerTestCaseService):
    SAME_SAFETY_CB: bool = False


class BinaryStateControllerDefaulDurationTestCase(BinaryStateControllerTestCaseService):
    DEFAULT_PULSE_DURATION: float = 10 * ms


class BinaryStateControllerRealtimeTestService(BinaryStateControllerRealtime):
    SERVICE_NAME = 'binary_state_controller_realtime_service'


class _TestSystemBSCRealtimeService(_TestSystemBSCRealtimeModule):
    BSC = BinaryStateControllerRealtimeTestService  # type: ignore[assignment]

    def _build_bsc(self, **kwargs):
        self.bsc = self.BSC(self, set_cb=self.set_cb, **kwargs)


class BinaryStateControllerRealtimeTestCase(BinaryStateControllerTestCaseService):
    TEST_SYSTEM = _TestSystemBSCRealtimeService  # type: ignore[assignment]


class BinaryStateControllerRealtimeFalseTestCase(BinaryStateControllerTestCaseService):
    TEST_SYSTEM = _TestSystemBSCRealtimeService  # type: ignore[assignment]
    REALTIME_KWARGS = {'realtime': False}


class BinaryStateControllerRealtimeTrueTestCase(BinaryStateControllerTestCaseService):
    TEST_SYSTEM = _TestSystemBSCRealtimeService  # type: ignore[assignment]
    REALTIME_KWARGS = {'realtime': True}
