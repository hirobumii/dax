from dax.util.artiq import get_managers
import pytest
from typing import Any, Generator

@pytest.fixture
def managers(request: pytest.FixtureRequest) -> Generator[Any, None, None]:
    """
    Fixture to set up and yield managers based on the provided device_db.

    Args:
        request (pytest.FixtureRequest): The pytest request object that provides access to the parametrized values.

    Yields:
        Any: The managers set up with the provided device_db.
        
    Examples:
        The below provide simple example on how to create a test with parametrize device_db.
        ```
        @pytest.mark.parametrize("device_db", [
            (
                {
                    "driver_test": {
                        "type": "local",
                        "module": "dax.util.controller",
                        "class": "LocalControllerAdapter",
                        "arguments": {
                            "controller_module": "test.util.test.test_controller_adapter", # module where the driver class is define
                            "controller_class": "DriverTest", # class name for the driver
                            "arguments": {"simulation": True}, # argument for the constructor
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
                        "class": "SubprocessControllerAdapter",
                        "arguments": {
                            "port": 3998,
                            "command": " python -m test.util.test.dummy_driver -p {port} --bind {bind}",
                        }
                    }
                }
            ) 
        ], indirect=True)
        def test_artiq_env(managers):
            artiq_env : HasEnvironment = EnvClass(managers)
            assert artiq_env is not None
            # call artiq_env methods
            # Add more assertions as needed
        ```
        
        The same thing can be done using artiq.EnvExperiment.
    """
    device_db = request.param
    
    # do something before setting up the managers
    # ...
    
    # setup managers
    managers = get_managers(device_db=device_db)
    yield managers
    
    # do something after using the managers
    # ...
