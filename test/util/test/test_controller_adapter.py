"""Test file for controller adapter feature."""
import pytest


@pytest.mark.parametrize("managers", [
    (
        {
            "lca": {
                "type": "local",
                "module": "dax.util.controller",
                "class": "LocalControllerAdapter",
                "arguments": {
                    "controller_module": "dax.sim.time",
                    "controller_class": "DaxTimeManager",
                    "arguments": {"ref_period": 1e-9},
                    "is_context": False,
                }
            },
            "driver_test": {
                "type": "local",
                "module": "dax.util.controller",
                "class": "SubprocessControllerAdapter",
                "arguments": {
                    "port": 3998,
                    "command": "python -m test.util.test.dummy_driver -p {port} --bind {bind}",
                }
            }
        }
    ),
    (
        {
            "driver_test": {
                "type": "local",
                "module": "dax.util.controller",
                "class": "LocalControllerAdapter",
                "arguments": {
                    "controller_module": "test.util.test.dummy_driver",
                    "controller_class": "DriverTest",
                    "arguments": {"simulation": False},
                    "is_context": False,
                }
            },
        }
    ),
    (
        {
            "driver_test": {
                "type": "local",
                "module": "dax.util.controller",
                "class": "LocalControllerAdapter",
                "arguments": {
                    "controller_module": "test.util.test.dummy_driver",
                    "controller_class": "DriverTest",
                    "arguments": {"simulation": True},
                    "is_context": False,
                }
            },
        }
    ),
], indirect=True)
def test_controller_adapter(managers):
    device_manager = managers[0]
    for device_name in device_manager.get_device_db():
        device = device_manager.get(device_name)
        assert device is not None