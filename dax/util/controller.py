import importlib
import logging
import os
import shlex
from sipyco.pc_rpc import Client
import subprocess
import time
from typing import Any, Dict, TYPE_CHECKING


__all__ = ["LocalControllerAdapter", "SubprocessControllerAdapter"]


_logger: logging.Logger = logging.getLogger(__name__)
"""The logger for this file."""


class LocalControllerAdapter:
    """Run a controller as a local driver using this adapter.

    When using this adapter, the controller class is instantiated and called directly.
    Only controller classes that do not need a dedicated process are potentially suitable for this adapter.
    """

    _is_context: bool
    _controller: Any

    def __init__(
        self,
        _: Any,  # dmgr
        controller_module: str,
        controller_class: str,
        arguments: Dict[str, Any],
        is_context: bool = True,
    ) -> None:
        assert isinstance(controller_module, str)
        assert isinstance(controller_class, str)
        assert isinstance(arguments, dict)
        assert all(isinstance(k, str) for k in arguments)
        assert isinstance(is_context, bool)

        # Store attributes
        self._is_context = is_context

        # Try to load controller class
        try:
            mod = importlib.import_module(controller_module)
            cls = getattr(mod, controller_class)
        except (ImportError, AttributeError) as e:
            raise ImportError(f'Cannot import controller class "{controller_module}.{controller_class}"') from e

        # Create controller class
        self._controller = self.create_controller(cls, **arguments)

        if self._is_context:
            self._controller.__enter__()

    @staticmethod
    def create_controller(cls: Any, *args: Any, **kwargs: Any) -> Any:
        """Create the controller.

        This method can be overridden to allow more complex controller creation.
        """
        return cls(*args, **kwargs)

    def close(self) -> None:
        if self._is_context:
            self._controller.__exit__(None, None, None)

    def __getattr__(self, item: str) -> Any:
        # Dynamically return attributes from controller
        return getattr(self._controller, item)


# Workaround required for Python<3.9
if TYPE_CHECKING:  # pragma: no cover
    _POPEN_T = subprocess.Popen[str]
else:
    _POPEN_T = subprocess.Popen


class SubprocessControllerAdapter:
    """Run a controller as a subprocess using this adapter.

    When using this adapter, a subprocess is spawned for the controller and an RPC client is instantiated.
    """

    _port: int
    _term_timeout: float
    _proc: _POPEN_T
    _client: Client

    def __init__(
        self,
        _: Any,  # dmgr
        port: int,
        command: str,
        host: str = "::1",
        term_timeout: float = 6.2
    ) -> None:
        assert isinstance(port, int)
        assert isinstance(command, str)
        assert isinstance(host, str)
        assert isinstance(term_timeout, float)

        # Store attributes
        self._port = port
        self._term_timeout = term_timeout

        # Create subprocess
        self._proc = subprocess.Popen(
            shlex.split(command.format(bind=host, port=port)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            universal_newlines=True,
        )

        try:
            for _ in range(10):
                if self._proc.poll() is None:
                    try:
                        # Create client
                        self._client = Client(host, port)
                    except ConnectionError:
                        # Wait longer to allow subprocess to start
                        time.sleep(0.1)
                    else:
                        break
                else:
                    raise Exception(f"subprocess for port {self._port} terminated unexpectedly")
            else:
                raise Exception(f"failed to create client for subprocess for port {self._port}")

        except Exception:
            self.__close_subprocess()

    def __close_client(self) -> None:
        # Close client
        try:
            self._client.close_rpc()
        except Exception:
            _logger.exception(f"failed to close client for port {self._port}")

    def __close_subprocess(self) -> None:
        if self._proc is None or self._proc.returncode is not None:
            _logger.info(f"subprocess for port {self._port} already terminated")
            return
        _logger.debug(f"terminating subprocess for port {self._port}")

        if os.name != "nt":
            try:
                self._proc.terminate()
            except ProcessLookupError:
                pass
            try:
                self._proc.wait(self._term_timeout)
                _logger.info(f"controller process for port {self._port} terminated")
                return
            except TimeoutError:
                _logger.warning(f"controller process for port {self._port} did not terminate, killing")
        try:
            self._proc.kill()
        except ProcessLookupError:
            pass
        try:
            self._proc.wait(self._term_timeout)
            _logger.info(f"controller process for port {self._port} killed")
            return
        except TimeoutError:
            _logger.warning(f"controller process for port {self._port} failed to die")

    def close(self) -> None:
        self.__close_client()
        self.__close_subprocess()

    def __getattr__(self, item: str) -> Any:
        # Dynamically return attributes from client
        return getattr(self._client, item)
