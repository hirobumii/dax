import unittest

import dax.util.artiq
import dax.util.controller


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
