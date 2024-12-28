import sys
import unittest

import dax.util.artiq
import dax.util.controller

from test.dummy_driver import DummyDriver
from test.network import find_free_port


class _TestDriver:

    def __init__(self):
        self._open = self._close = self._enter = self._exit = 0

    def open(self):
        self._open += 1

    def close(self):
        self._close += 1

    def __enter__(self):
        self._enter += 1

    def __exit__(self, *_):
        self._exit += 1


class ControllerTestCase(unittest.TestCase):

    def test_lca(self):
        lca = dax.util.controller.LocalControllerAdapter(None, __name__, _TestDriver.__name__, {}, is_context=True)
        try:
            self.assertEqual(lca._controller._open, 0)
            self.assertEqual(lca._controller._close, 0)
            self.assertEqual(lca._controller._enter, 1)  # is_context=True calls __enter__()
            self.assertEqual(lca._controller._exit, 0)

            lca.open()
            self.assertEqual(lca._controller._open, 1)  # open() call
            self.assertEqual(lca._controller._close, 0)
            self.assertEqual(lca._controller._enter, 1)
            self.assertEqual(lca._controller._exit, 0)

            lca.close()
            self.assertEqual(lca._controller._open, 1)
            self.assertEqual(lca._controller._close, 0)  # close() closes the adapter, which calls __exit__()
            self.assertEqual(lca._controller._enter, 1)
            self.assertEqual(lca._controller._exit, 1)  # close() closes the adapter, which calls __exit__()
        finally:
            lca.close()

    def test_sca(self):
        sca = dax.util.controller.SubprocessControllerAdapter(
            None,
            find_free_port(),
            f"{sys.executable} -m {DummyDriver.__module__} -p {{port}} --bind {{bind}} --no-localhost-bind",
            host="127.0.0.1",  # Run on IPv4 for testing in docker
        )
        try:
            assert sca.ping()
        finally:
            sca.close()
