import dax.base.system
from dax.modules.binary_state_controller import BinaryStateControllerBase, BinaryStateControllerRealtimeBase


__all__ = ['BinaryStateControllerService', 'BinaryStateControllerRealtimeService']


class BinaryStateControllerService(BinaryStateControllerBase, dax.base.system.DaxService):
    """Class for a service which controlls binary states"""
    pass


class BinaryStateControllerRealtimeService(BinaryStateControllerRealtimeBase, dax.base.system.DaxService):
    """Class for a service which controlls binary states in realtime"""
    pass
