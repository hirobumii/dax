import unittest

import dax.util.test.coredevice
from test.environment import CI_ENABLED, NIX_ENV

__all__ = ['CoredeviceCompileTestCase']


@unittest.skipUnless(NIX_ENV, 'Not in a Nix environment')
@unittest.skipUnless(CI_ENABLED, 'Not in a CI environment, skipping compilation test')
class CoredeviceCompileTestCase(dax.util.test.coredevice.CompileTestCase):
    pass
