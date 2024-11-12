import dax.base.system
from dax.modules.binary_state_controller import BinaryStateControllerBase, BinaryStateControllerRealtimeBase


class BinaryStateControllerService(BinaryStateControllerBase, dax.base.system.DaxService):
    """Context class for a service which controlls binary states"""
    pass


class BinaryStateControllerRealtimeService(BinaryStateControllerRealtimeBase, dax.base.system.DaxService):
    """Context class for a service which controlls binary states in realtime"""
    pass
