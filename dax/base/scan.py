from __future__ import annotations

import abc
import typing
import enum
import itertools
import collections
import collections.abc
import pathlib
import random
import h5py

import numpy as np

from artiq.language.core import portable, host_only
from artiq.language.environment import BooleanValue, NumberValue
from artiq.language.types import TBool, TInt32, TNone
from artiq.language.scan import ScanObject, Scannable

import dax.base.control_flow
import dax.util.artiq
import dax.util.artiq_version

__all__ = ['DaxScanIndexType', 'DaxScan', 'DaxScanReader', 'DaxScanChain', 'DaxScanZip']

_S_T = typing.Union[ScanObject, typing.Sequence[typing.Any]]  # Scan object type
_M_T = typing.Callable[[typing.Any], typing.Any]  # Map function for keys in points

# Workaround required for Python<3.9
if typing.TYPE_CHECKING:  # pragma: no cover
    _SD_T = collections.OrderedDict[str, _S_T]  # Scan dict type
else:
    _SD_T = collections.OrderedDict


class DaxScanIndexType(enum.IntEnum):
    """Enum for selecting scan index type."""

    DISABLE = False
    """Disable scan index."""
    ENABLE = True
    """Enable scan index."""
    FLAG = enum.auto()
    """Enable scan index and replace with boolean flags to indicate if a scannable has changed value."""
    INDEX_FLAG = enum.auto()
    """Enable scan index with both indices and flags as a tuple."""


def _flag_generator(period: int, length: int) -> typing.Generator[bool, None, None]:
    """Generator for flags."""
    for _ in range(length):
        yield True
        for _ in range(period - 1):
            yield False


class _ScanProductGenerator:
    """Generator class for a cartesian product of scans.

    This class is inspired by the ARTIQ MultiScanManager class.
    """

    _keys: typing.Sequence[str]
    _scans: typing.Sequence[_S_T]
    _enable_point: bool
    _enable_index: DaxScanIndexType
    _length: typing.Optional[int]

    class _ScanItem:
        kernel_invariants: typing.Set[str]

        def __init__(self, **kwargs: typing.Any):
            # Create kernel invariants attribute
            super(_ScanProductGenerator._ScanItem, self).__setattr__('kernel_invariants', set())
            # Set all kwargs as attributes
            for k, v in kwargs.items():
                setattr(self, k, v)

        def __repr__(self) -> str:
            """Return a string representation of this object."""
            attributes: str = ', '.join(f'{k}={getattr(self, k)}' for k in self.kernel_invariants)
            return f'{self.__class__.__name__}: {attributes}'

        def __setattr__(self, key: str, value: typing.Any) -> None:
            # Set attribute by calling super
            super(_ScanProductGenerator._ScanItem, self).__setattr__(key, value)
            # Add attribute to kernel invariants
            self.kernel_invariants.add(key)

    class ScanPoint(_ScanItem):
        pass

    class ScanIndex(_ScanItem):
        pass

    def __init__(
        self,
        scans: _SD_T,
        *,
        enable_point: bool = True,
        enable_index: typing.Union[bool, DaxScanIndexType] = DaxScanIndexType.ENABLE,
        randomize_index: bool = False
    ):
        """Create a new scan product generator.

        The ``enable_point``/``enable_index`` parameters can be used to disable point/index object population,
        reducing the memory footprint of the scan (i.e. the kernel size).

        When using ``randomize_index``, a seed must be provided to ensure a reproducible randomization.
        The user needs to explicitly pass this seed to the :class:`ScanObject` class.
        We recommend using a seed source such as ``time.time()``, ``time.time_ns()``, or ``os.urandom()``.

        :param scans: A list of tuples with the key and values of the scan
        :param enable_point: If :const:`False`, empty point objects are returned
        :param enable_index: If :const:`False`, empty index objects are returned
        :param randomize_index: If :const:`True`, randomize index if scan is randomized
        """
        assert isinstance(scans, collections.OrderedDict), 'Scans must be of type OrderedDict'
        assert isinstance(enable_point, bool), 'The enable point flag must be of type bool'
        assert isinstance(enable_index, (bool, DaxScanIndexType)), \
            'The enable index flag must be of type bool or DaxScanIndexType'
        assert isinstance(randomize_index, bool), 'The randomize index flag must be of type bool'

        # Unpack scan tuples
        self._keys = list(scans.keys())
        self._scans = list(scans.values())
        # Store flags
        self._enable_point = enable_point
        self._enable_index = DaxScanIndexType(enable_index)
        self._randomize_index = randomize_index
        # Store internal state
        self._length = None

    def _point_generator(self) -> typing.Iterator[ScanPoint]:
        """Returns a generator for scan points."""
        if self._enable_point:
            for values in itertools.product(*self._scans):
                yield self.ScanPoint(**{k: v for k, v in zip(self._keys, values)})
        else:
            # Create one empty scan point
            sp = self.ScanPoint()
            for _ in range(len(self)):
                # Yield the empty scan point object for all
                yield sp

    def _get_flags(self) -> typing.Sequence[typing.Iterator[bool]]:
        # Create flag generators
        length = len(self)
        period = 1
        flags = []
        for s in reversed(self._scans):
            flags.append(_flag_generator(period, length))
            period *= len(s)
        flags.reverse()

        return flags

    def _get_indexables(self) -> typing.Sequence[typing.Sequence[int]]:
        # Create list with indices for each scan
        indexables = [list(range(len(s))) for s in self._scans]

        if self._randomize_index:
            # Shuffle randomized indices where needed
            for s, i in zip(self._scans, indexables):
                if getattr(s, 'randomize', None):  # Dynamically get attribute to circumvent typing issues
                    seed = getattr(s, 'seed', None)  # Dynamically get attribute to circumvent typing issues
                    if seed is None:
                        raise ValueError('Cannot randomize indices without explicit seed (e.g. seed=time.time())')
                    else:
                        if dax.util.artiq_version.ARTIQ_MAJOR_VERSION >= 7:
                            random.Random(seed).shuffle(i)
                        else:  # pragma: no cover
                            # This used to be the shuffle method used in ARTIQ 6 and earlier
                            # https://github.com/m-labs/artiq/commit/329c5c1af80757918eddba21be3afafd0cf19281
                            rng = random.Random(seed)
                            random.shuffle(i, rng.random)

        # Return indexables
        return indexables

    def _index_generator(self) -> typing.Iterator[ScanIndex]:
        """Returns a generator for scan indices."""
        if self._enable_index is DaxScanIndexType.DISABLE:
            # Yield the empty scan index object for all
            si = self.ScanIndex()  # Create one empty scan index and reuse object
            for _ in range(len(self)):
                yield si

        elif self._enable_index is DaxScanIndexType.ENABLE:
            # Yield a scan index object for every set of indices (i.e. the product of indexables)
            for indices in itertools.product(*self._get_indexables()):
                yield self.ScanIndex(**{k: np.int32(v) for k, v in zip(self._keys, indices)})

        elif self._enable_index is DaxScanIndexType.FLAG:
            # Yield a scan index object for every set of flags
            for flags in zip(*self._get_flags()):
                yield self.ScanIndex(**{k: v for k, v in zip(self._keys, flags)})

        elif self._enable_index is DaxScanIndexType.INDEX_FLAG:
            # Yield a scan index object for every set of indices/flags
            for indices, flags in zip(itertools.product(*self._get_indexables()), zip(*self._get_flags())):
                yield self.ScanIndex(**{k: (np.int32(i), f) for k, i, f in zip(self._keys, indices, flags)})

        else:
            # Index type not implemented
            raise NotImplementedError(self._enable_index)

    def __iter__(self) -> typing.Iterator[typing.Tuple[ScanPoint, ScanIndex]]:
        """Returns a generator that returns tuples of a scan point and a scan index."""
        # Storing a list of tuples instead of two list hopefully results in better data locality
        return zip(self._point_generator(), self._index_generator())

    def __len__(self) -> int:
        """Get the total length of the scan product."""
        if self._length is None:
            # Calculate length
            self._length = int(np.prod([len(s) for s in self._scans]))  # Cast to int for typing

        # Return length
        return self._length


class DaxScan(dax.base.control_flow.DaxControlFlow, abc.ABC):
    """Scanning class for standardized scanning functionality.

    Users can inherit this class to implement their scanning experiments.
    The first step is to build the scan by overriding the :func:`build_scan` function.
    Use the :func:`add_scan` function to add normal ARTIQ scannables to this scan object.
    Scannable iterators can be added using the :func:`add_iterator` function.
    Static scans can be added using the :func:`add_static_scan` function.
    Regular ARTIQ functions are available to obtain other arguments.

    Adding multiple scans results automatically in a multidimensional scan by scanning over
    all value combinations in the cartesian product of the scans.
    The first scan added represents the dimension which is only scanned once.
    All next scans are repeatedly performed to form the cartesian product.
    To chain multiple scans into a single dimension, see :class:`DaxScanChain`.
    To zip multiple scans into a single dimension, see :class:`DaxScanZip`.

    The scan class inherits from the :class:`dax.base.control_flow.DaxControlFlow` class for setup and cleanup
    procedures. The :func:`prepare` and :func:`analyze` functions are not implemented by the scan class,
    but users are free to provide their own implementations.

    The following functions can be overridden to define scanning behavior:

    1. :func:`dax.base.control_flow.DaxControlFlow.host_setup`
    2. :func:`dax.base.control_flow.DaxControlFlow.device_setup`
    3. :func:`run_point` (must be implemented)
    4. :func:`dax.base.control_flow.DaxControlFlow.device_cleanup`
    5. :func:`dax.base.control_flow.DaxControlFlow.host_cleanup`

    Finally, the :func:`dax.base.control_flow.DaxControlFlow.host_enter` and
    :func:`dax.base.control_flow.DaxControlFlow.host_exit` functions can be overridden to implement any
    functionality executed once at the start of or just before leaving the :func:`run` function.

    To exit a scan early, call the :func:`stop_scan` function.

    By default, an infinite scan option is added to the arguments which allows infinite looping over the available
    points. An infinite scan can be stopped by using the :func:`stop_scan` function or by using
    the "Terminate experiment" button in the dashboard.
    It is possible to disable the infinite scan argument for an experiment by setting the
    :attr:`INFINITE_SCAN_ARGUMENT` class attribute to :const:`False`.
    The default setting of the infinite scan argument can be modified by setting the
    :attr:`INFINITE_SCAN_DEFAULT` class attribute.

    The :func:`run_point` function has access to a point and an index argument.
    Users can disable the point or index argument to reduce the memory footprint of the experiment.
    The :attr:`ENABLE_SCAN_POINT` and :attr:`ENABLE_SCAN_INDEX` attributes can be used to configure this behavior.
    By default, both are enabled. When the point or index is disabled, the passed point or index argument will be empty.
    :attr:`ENABLE_SCAN_INDEX` can be configured either with a bool or an enum :class:`DaxScanIndexType`.
    See :class:`DaxScanIndexType` for additional options and features for the index.
    The index argument is normally sequential to indicate how far the scan has progressed for a certain dimension.
    The index can also be randomized if the scan (i.e. dimension) is randomized using :attr:`RANDOMIZE_SCAN_INDEX`.
    See its documentation for detailed information on how to use this feature.

    In case scanning is performed in a kernel, users are responsible for setting
    up the right devices to actually run a kernel.

    Arguments passed to the :func:`build` function are passed to the super class for
    compatibility with other libraries and abstraction layers.
    It is still possible to pass arguments to the :func:`build_scan` function by using special
    keyword arguments of the :func:`build` function of which the keywords are defined
    in the :attr:`SCAN_ARGS_KEY` and :attr:`SCAN_KWARGS_KEY` attributes.
    """

    INFINITE_SCAN_ARGUMENT: typing.ClassVar[bool] = True
    """Flag to enable the infinite scan argument."""
    INFINITE_SCAN_DEFAULT: typing.ClassVar[bool] = False
    """Default setting of the infinite scan."""

    ENABLE_SCAN_POINT: typing.ClassVar[bool] = True
    """Flag to enable the point argument in the run_point() function."""
    ENABLE_SCAN_INDEX: typing.ClassVar[typing.Union[bool, DaxScanIndexType]] = DaxScanIndexType.ENABLE
    """Flag to configure the index argument in the run_point() function."""
    RANDOMIZE_SCAN_INDEX: typing.ClassVar[bool] = False
    """Flag to randomize scan index if scan is randomized.

    When using ``RANDOMIZE_SCAN_INDEX``, a seed must be provided to ensure a reproducible randomization.
    The user needs to explicitly pass this seed to the :class:`ScanObject` class.
    We recommend using a seed source such as ``time.time()``, ``time.time_ns()``, or ``os.urandom()``.
    """

    SCAN_GROUP: typing.ClassVar[str] = 'scan'
    """The group name for archiving data."""
    SCAN_KEY_FORMAT: typing.ClassVar[str] = f'{SCAN_GROUP}/{{key}}'
    """Dataset key format for archiving independent scans."""
    SCAN_PRODUCT_GROUP: typing.ClassVar[str] = 'product'
    """The sub-group name for archiving product data."""
    SCAN_PRODUCT_KEY_FORMAT: typing.ClassVar[str] = f'{SCAN_GROUP}/{SCAN_PRODUCT_GROUP}/{{key}}'
    """Dataset key format for archiving scan products."""

    SCAN_ARGS_KEY: typing.ClassVar[str] = 'scan_args'
    """:func:`build` keyword argument for positional arguments passed to :func:`build_scan`."""
    SCAN_KWARGS_KEY: typing.ClassVar[str] = 'scan_kwargs'
    """:func:`build` keyword argument for keyword arguments passed to :func:`build_scan`."""

    __in_build: bool
    __scan_elements_initialized: bool
    _dax_scan_scannables: _SD_T
    _dax_scan_infinite: bool
    _dax_scan_elements: typing.List[typing.Any]
    _dax_scan_index: np.int32
    _dax_scan_cancel: bool

    def build(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        """Build the scan object using the :func:`build_scan` function.

        Normally users would build their scan object by overriding the :func:`build_scan` function.
        In specific cases where this function might be overridden, do not forget to call ``super().build()``.

        :param args: Positional arguments forwarded to the superclass
        :param kwargs: Keyword arguments forwarded to the superclass (includes args and kwargs for :func:`build_scan`)
        """

        assert isinstance(self.INFINITE_SCAN_ARGUMENT, bool), 'Infinite scan argument flag must be of type bool'
        assert isinstance(self.INFINITE_SCAN_DEFAULT, bool), 'Infinite scan default flag must be of type bool'
        assert isinstance(self.ENABLE_SCAN_POINT, bool), 'Enable scan point flag must be of type bool'
        assert isinstance(self.ENABLE_SCAN_INDEX, (bool, DaxScanIndexType)), \
            'Enable scan index flag must be of type bool or DaxScanIndexType'
        assert isinstance(self.RANDOMIZE_SCAN_INDEX, bool), 'Randomize scan index flag must be of type bool'
        assert isinstance(self.SCAN_GROUP, str), 'Scan group must be of type str'
        assert isinstance(self.SCAN_KEY_FORMAT, str), 'Scan key format must be of type str'
        assert isinstance(self.SCAN_PRODUCT_GROUP, str), 'Scan product group must be of type str'
        assert isinstance(self.SCAN_PRODUCT_KEY_FORMAT, str), 'Scan product key format must be of type str'
        assert isinstance(self.SCAN_ARGS_KEY, str), 'Scan args keyword must be of type str'
        assert isinstance(self.SCAN_KWARGS_KEY, str), 'Scan kwargs keyword must be of type str'

        # Obtain the scan args and kwargs
        scan_args: typing.Sequence[typing.Any] = kwargs.pop(self.SCAN_ARGS_KEY, ())
        scan_kwargs: typing.Dict[str, typing.Any] = kwargs.pop(self.SCAN_KWARGS_KEY, {})
        assert isinstance(scan_args, collections.abc.Sequence), 'Scan args must be a sequence'
        assert isinstance(scan_kwargs, dict), 'Scan kwargs must be a dict'
        assert all(isinstance(k, str) for k in scan_kwargs), 'All scan kwarg keys must be of type str'

        # Initialize variables
        self.__in_build = False
        self.__scan_elements_initialized = False

        # Make properties kernel invariant
        self.update_kernel_invariants('is_infinite_scan', 'is_terminated_scan')

        # Call super and forward arguments, for compatibility with other libraries
        # noinspection PyArgumentList
        super(DaxScan, self).build(*args, **kwargs)

        # Collection of scannables
        self._dax_scan_scannables = collections.OrderedDict()

        # Build this scan (no args or kwargs available)
        self.logger.debug('Building scan')
        self.__in_build = True
        # noinspection PyArgumentList
        self.build_scan(*scan_args, **scan_kwargs)
        self.__in_build = False

        if self.INFINITE_SCAN_ARGUMENT:
            # Add an argument for infinite scan
            self._dax_scan_infinite = self.get_argument(
                'Infinite scan',
                BooleanValue(self.INFINITE_SCAN_DEFAULT),
                group='DAX.scan',
                tooltip='Loop infinitely over the scan points'
            )
        else:
            # If infinite scan argument is disabled, the value is always the default one
            self._dax_scan_infinite = self.INFINITE_SCAN_DEFAULT

        # Update kernel invariants
        self.update_kernel_invariants('_dax_scan_infinite')

    @abc.abstractmethod
    def build_scan(self) -> None:  # pragma: no cover
        """Users should override this method to build their scan.

        To build the scan, use the :func:`add_scan`, :func:`add_iterator`, and :func:`add_static_scan` functions.
        Additionally, users can also add normal arguments using the standard ARTIQ functions.

        It is possible to pass arguments from the constructor to this function using the
        keyword arguments defined in :attr:`SCAN_ARGS_KEY` and :attr:`SCAN_KWARGS_KEY` (see :class:`DaxScan`).
        """
        pass

    @property
    def is_infinite_scan(self) -> bool:
        """:const:`True` if the scan was set to be an infinite scan."""
        if hasattr(self, '_dax_scan_infinite'):
            return self._dax_scan_infinite
        else:
            raise AttributeError('is_scan_infinite can only be obtained after build() was called')

    @host_only
    def add_scan(self, key: str, name: str, scannable: Scannable, *,
                 group: typing.Optional[str] = None, tooltip: typing.Optional[str] = None) -> None:
        """Register a scannable.

        The first scan added represents the dimension which is only scanned once.
        All next scans are repeatedly performed to form the cartesian product.
        Hence, the last added scan will be repeated the most times.

        Note that scans can be reordered using the :func:`set_scan_order` function.
        The order in the ARTIQ dashboard will not change, but the product will be generated differently.

        Scannables are normal ARTIQ :class:`Scannable` objects and will appear in the user interface.

        This function can only be called in the :func:`build_scan` function.

        :param key: Unique key of the scan, used to obtain the value later
        :param name: The name of the argument
        :param scannable: An ARTIQ :class:`Scannable` object
        :param group: The argument group name
        :param tooltip: The shown tooltip
        """
        assert isinstance(key, str), 'Key must be of type str'
        assert isinstance(name, str), 'Name must be of type str'
        assert isinstance(group, str) or group is None, 'Group must be of type str or None'
        assert isinstance(tooltip, str) or tooltip is None, 'Tooltip must be of type str or None'

        # Verify this function was called in the build_scan() function
        if not self.__in_build:
            raise RuntimeError('add_scan() can only be called in the build_scan() method')

        # Verify type of the given scannable
        if not isinstance(scannable, Scannable):
            raise TypeError('The given processor is not a scannable')

        # Verify the key is valid and not in use
        if not key.isidentifier():
            raise ValueError(f'Provided key "{key}" is not valid')
        if key in self._dax_scan_scannables:
            raise LookupError(f'Provided key "{key}" is already in use')

        # Add argument to scannables
        self._dax_scan_scannables[key] = self.get_argument(name, scannable, group=group, tooltip=tooltip)

    @host_only
    def add_iterator(self, key: str, name: str, default: int, *,
                     group: typing.Optional[str] = None, tooltip: typing.Optional[str] = None) -> None:
        """Register a scannable iterator.

        An iterator is handled the same as a regular scan (see :func:`add_scan`).
        The difference is that an iterator only adds a number value field to the user interface.

        :param key: Unique key of the scan, used to obtain the value later
        :param name: The name of the argument
        :param default: The default value of the iterator
        :param group: The argument group name
        :param tooltip: The shown tooltip
        """
        assert isinstance(key, str), 'Key must be of type str'
        assert isinstance(name, str), 'Name must be of type str'
        assert isinstance(group, str) or group is None, 'Group must be of type str or None'
        assert isinstance(tooltip, str) or tooltip is None, 'Tooltip must be of type str or None'

        # Verify this function was called in the build_scan() function
        if not self.__in_build:
            raise RuntimeError('add_iterator() can only be called in the build_scan() method')

        # Verify type and value of the given default
        if not isinstance(default, int):
            raise TypeError('The given default value must be an int')
        if not default > 0:
            raise ValueError('The given default must be greater than zero')

        # Verify the key is valid and not in use
        if not key.isidentifier():
            raise ValueError(f'Provided key "{key}" is not valid')
        if key in self._dax_scan_scannables:
            raise LookupError(f'Provided key "{key}" is already in use')

        # Add argument
        num_iterations = self.get_argument(
            name,
            NumberValue(default, **dax.util.artiq_version.number_value_kwargs(step=1, min=1, ndecimals=0)),
            group=group,
            tooltip=tooltip,
        )

        # Add iterator to the list of scannables
        self._dax_scan_scannables[key] = list(range(num_iterations)) if isinstance(num_iterations, int) else []

    @host_only
    def add_static_scan(self, key: str, points: typing.Sequence[typing.Any]) -> None:
        """Register a static scan.

        A static scan is handled the same as a regular scan (see :func:`add_scan`).
        The difference is that a static scan has predefined points and
        therefore does not appear in the user interface.

        :param key: Unique key of the scan, used to obtain the value later
        :param points: A sequence with points
        """
        assert isinstance(key, str), 'Key must be of type str'

        # Verify this function was called in the build_scan() function
        if not self.__in_build:
            raise RuntimeError('add_static_scan() can only be called in the build_scan() method')

        # Verify type of the points
        if isinstance(points, np.ndarray):
            if not any(np.issubdtype(points.dtype, t)
                       for t in [np.int32, np.int64, np.floating, np.bool_, np.character]):
                raise TypeError('The NumPy point type is not supported')
            if points.ndim != 1:
                raise TypeError('Only NumPy arrays with one dimension are supported')
        elif isinstance(points, collections.abc.Sequence):
            if not all(isinstance(e, type(points[0])) for e in points):
                raise TypeError('The point types must be homogeneous')
            if len(points) > 0:
                if not isinstance(points[0], (int, float, bool, str, tuple)):
                    raise TypeError('The point type is not supported')
                if isinstance(points[0], tuple):
                    if not all(all(isinstance(e, (int, float, bool, str)) for e in p) for p in points):
                        raise TypeError('The tuple point type is not supported')
        else:
            raise TypeError('Points must be a sequence or array')

        # Verify the key is valid and not in use
        if not key.isidentifier():
            raise ValueError(f'Provided key "{key}" is not valid')
        if key in self._dax_scan_scannables:
            raise LookupError(f'Provided key "{key}" is already in use')

        # Add points to the list of scannables
        self._dax_scan_scannables[key] = points

    @host_only
    def set_scan_order(self, *keys: str) -> None:
        """Set the scan order given a sequence of keys.

        The given sequence of scan keys will determine the new order of the scans.
        In the list of scans, the given keys will be moved to the end of the list in the given order.
        Keys of scans that are not in the new scan order will remain in their relative position.
        For more information about the order of scans and the cartesian product, see :func:`add_scan`.

        This function can only be called in the :func:`build_scan` function.

        :param keys: The scan keys in the desired order
        """

        # Verify this function was called in the build_scan() function
        if not self.__in_build:
            raise RuntimeError('set_scan_order() can only be called in the build_scan() method')

        for k in keys:
            # Move key to the end of the list
            self._dax_scan_scannables.move_to_end(k)

    @host_only
    def map_scan(self, key: str, map_fn: _M_T) -> None:
        """Map values of a scan.

        Given a key and a map function, map all values of a scan.
        For example, this function can be used to convert the values of a scan to machine units.

        This function can only be used before :func:`init_scan_elements` and after :func:`build_scan`
        was called. In practice, this means that this function will normally be used in the
        :func:`prepare` or start of the :func:`run` phase of the experiment.

        :param key: The scan key of interest
        :param map_fn: The function that maps the values of the given scan
        """
        assert isinstance(key, str), 'Key must be of type str'
        assert callable(map_fn), 'Map function must be callable'

        # Verify the key is valid and existing
        if not key.isidentifier():
            raise ValueError(f'Provided key "{key}" is not valid')
        if key not in self._dax_scan_scannables:
            raise LookupError(f'Provided key "{key}" does not exist')

        # Check that scan elements are not initialized yet
        if self.__scan_elements_initialized:
            raise RuntimeError('Cannot map scans after scan elements are initialized')

        # Map scan
        self._dax_scan_scannables[key] = [map_fn(v) for v in self._dax_scan_scannables[key]]

    @host_only
    def get_scan_points(self) -> typing.OrderedDict[str, typing.List[typing.Any]]:
        """Get the cartesian product of scan points for analysis.

        A list of values is returned on a per-key basis.
        The values are returned with the same order as provided to the actual run,
        as the cartesian product of all scannables.

        To get the values without applying the product, see :func:`get_scannables`.

        This function will call :func:`init_scan_elements`. Normally, it means this
        function can be safely called in the prepare phase or later.

        NOTE: If :attr:`ENABLE_SCAN_POINT` is disabled, this function will return empty lists.

        :return: An ordered dict (based on the scan order) containing all the scan points on a per-key basis
        """
        self.init_scan_elements()
        if self.ENABLE_SCAN_POINT:
            return collections.OrderedDict((key, [getattr(point, key) for point, _ in self._dax_scan_elements])
                                           for key in self._dax_scan_scannables)
        else:
            return collections.OrderedDict((key, []) for key in self._dax_scan_scannables)

    @host_only
    def get_scan_keys(self) -> typing.Sequence[str]:
        """Get the scan keys.

        :return: An ordered sequence of scan keys (based on the scan order)
        """
        return list(self._dax_scan_scannables.keys())

    @host_only
    def get_scannables(self) -> typing.OrderedDict[str, typing.List[typing.Any]]:
        """Get the scan points without product.

        For every key, a list of scan values is returned.
        These values are the individual values for each key, without applying the product.

        To get the values including the product, see :func:`get_scan_points`.

        :return: An ordered dict (based on the scan order) containing the individual scan values on a per-key basis
        """
        return collections.OrderedDict((key, list(scannable)) for key, scannable in self._dax_scan_scannables.items())

    @host_only
    def init_scan_elements(self) -> None:
        """Initialize the list of scan elements.

        By default, this is called at the beginning of :func:`run`, however it may be called in :func:`prepare` if the
        user desires the ability to call :func:`get_scan_points` before :func:`run`.
        It is safe to call this function multiple times.
        """
        if not self.__scan_elements_initialized:
            # Check if build() was called
            if not hasattr(self, '_dax_scan_scannables'):
                raise AttributeError('DaxScan.build() was not called')
            # Check we are not in build right now
            if self.__in_build:
                raise RuntimeError('init_scan_elements() cannot be called in the build_scan() method')

            # Make the scan elements
            if self._dax_scan_scannables:
                self._dax_scan_elements = list(
                    _ScanProductGenerator(
                        self._dax_scan_scannables,
                        enable_point=self.ENABLE_SCAN_POINT,
                        enable_index=self.ENABLE_SCAN_INDEX,
                        randomize_index=self.RANDOMIZE_SCAN_INDEX
                    )
                )
            else:
                self._dax_scan_elements = []
            self.__scan_elements_initialized = True
            self.update_kernel_invariants('_dax_scan_elements')
            self.logger.debug(f'Prepared {len(self._dax_scan_elements)} scan point(s) '
                              f'with {len(self._dax_scan_scannables)} scan parameter(s)')

    """Internal control flow functions"""

    @portable
    def _dax_control_flow_while(self) -> TBool:
        return self._dax_scan_index < len(self._dax_scan_elements)

    def _dax_control_flow_is_kernel(self) -> bool:
        return dax.util.artiq.is_kernel(self.run_point)

    @portable
    def _dax_control_flow_run(self):  # type: () -> None
        # Clear cancel flag
        self._dax_scan_cancel = False

        # Run for one point
        point, index = self._dax_scan_elements[self._dax_scan_index]
        self.run_point(point, index)

        if not self._dax_scan_cancel:
            # Increment index
            self._dax_scan_index += np.int32(1)

            # Handle infinite scan
            if self._dax_scan_infinite and self._dax_scan_index == len(self._dax_scan_elements):
                self._dax_scan_index = np.int32(0)

    """Scan-specific functionality"""

    @host_only
    def run(self) -> None:
        # Initialize scan elements
        self.init_scan_elements()

        if not self._dax_scan_elements:
            # There are no scan points
            self.logger.warning('No scan points found, aborting experiment')
            return

        # Reporting infinite scan flag
        self.logger.debug(f'Infinite scan: {self.is_infinite_scan}')

        for key, scannable in self._dax_scan_scannables.items():
            # Archive values of independent scan
            self.set_dataset(self.SCAN_KEY_FORMAT.format(key=key), [e for e in scannable], archive=True)
            if self.ENABLE_SCAN_POINT:
                # Archive cartesian product of scan point (separate dataset for every key)
                self.set_dataset(self.SCAN_PRODUCT_KEY_FORMAT.format(key=key),
                                 [getattr(point, key) for point, _ in self._dax_scan_elements], archive=True)

        # Index of current scan element
        self._dax_scan_index = np.int32(0)
        # Cancel flag
        self._dax_scan_cancel = False

        # Call super
        super(DaxScan, self).run()

    @portable
    def get_scan_index(self) -> TInt32:
        """Get the current scan index.

        When called from the :func:`host_setup` or :func:`device_setup` functions,
        the return value is the index of the following :func:`run_point` call.
        When called from the :func:`run_point` function, the return value is the current index.
        When called from the :func:`host_cleanup` or :func:`device_cleanup` functions,
        the return value is the index of the last :func:`run_point` call plus one.

        When called after :func:`stop_scan` was called, the return value is undefined.

        See also :func:`set_scan_index`, :func:`cancel_point`, and :func:`stop_scan`.
        """
        return self._dax_scan_index

    @portable
    def set_scan_index(self, index: TInt32) -> TNone:
        """Set the current scan index.

        When called from the :func:`host_setup` or :func:`device_setup` functions,
        the provided index will apply to the following :func:`run_point` call.
        When called from the :func:`run_point` function,
        the provided index plus one is applied to the following :func:`run_point` call.
        When called from the :func:`host_cleanup` or :func:`device_cleanup` functions,
        the provided index will apply to the following :func:`run_point` call.

        This function should not be called after :func:`stop_scan` was called.

        See also :func:`get_scan_index`, :func:`cancel_point`, and :func:`stop_scan`.

        :param index: The new index, must be greater or equal to zero and less than the number of scan elements
        """
        if index < 0 or index >= len(self._dax_scan_elements):
            raise ValueError("scan index out of range")
        self._dax_scan_index = np.int32(index)

    @portable
    def cancel_point(self) -> TNone:
        """Cancel the current scan point.

        This function can **only** be called from the :func:`run_point` function.
        When called, the next increment of the scan index (see :func:`get_scan_index` and :func:`set_scan_index`) is
        cancelled, which effectively means that the same point will run again and the next call to :func:`run_point`
        will yield the exact same values.
        """
        self._dax_scan_cancel = True

    @portable
    def stop_scan(self):  # type: () -> None
        """Stop the scan after the current point.

        This function should only be called from the :func:`run_point` function.
        """

        # Stop the scan by moving the index to the end (+1 to differentiate with infinite scan)
        self._dax_scan_index = np.int32(len(self._dax_scan_elements) + 1)

    @property
    def is_terminated_scan(self) -> bool:
        """:const:`True` if the scan was terminated by the user."""
        return self._dax_control_flow_is_terminated

    """End-user functions"""

    @abc.abstractmethod
    def run_point(self, point, index):  # type: (typing.Any, typing.Any) -> None  # pragma: no cover
        """Code to run for a single point, called as many times as there are points.

        :param point: Point object containing the current scan parameter values
        :param index: Index object containing the current scan parameter indices (if enabled)
        """
        pass


class DaxScanReader:
    """Reader class to retrieve scan data from and HDF5 archive or a live :class:`DaxScan` object.

    This class will read an HDF5 file, extract scan data, and expose it through attributes.
    It is also possible to provide a :class:`DaxScan` object as source and the same data
    will be exposed, though :class:`DaxScan` also provides methods to obtain data directly.

    :attr:`keys` is a list of keys for which scan data is available.

    :attr:`scannables` is a dict which for each key contains the list of values.
    These values are the individual values for each key, without applying the product.

    :attr:`scan_points` is a dict with for each key contains the list of scan points.
    The values are returned with the same order as was provided to the actual run,
    as the cartesian product of all scannables.
    """

    keys: typing.List[str]
    """A list of keys for which scan data is available."""
    scannables: typing.Dict[str, typing.List[typing.Any]]
    """A dict which for each key contains the list of values."""
    scan_points: typing.Dict[str, typing.List[typing.Any]]
    """A dict which for each key contains the list of scan points."""

    def __init__(self, source: typing.Union[DaxScan, str, pathlib.Path, h5py.File], *,
                 hdf5_group: typing.Optional[str] = None):
        """Create a new DAX.scan reader object.

        :param source: The source of the scan data
        :param hdf5_group: HDF5 group containing the data, defaults to root of the HDF5 file
        """
        assert isinstance(hdf5_group, str) or hdf5_group is None

        # Input conversion
        if isinstance(source, str):
            source = pathlib.Path(source)
        if isinstance(source, pathlib.Path):
            # Open HDF5 file
            source = h5py.File(source.expanduser().resolve(), mode='r')

        if isinstance(source, DaxScan):
            # Get data from scan object
            self.scannables = source.get_scannables()
            self.scan_points = source.get_scan_points()
            self.keys = list(self.scannables.keys())

        elif isinstance(source, h5py.File):
            # Construct HDF5 group name
            path = [] if hdf5_group is None else [hdf5_group]
            group_name = '/'.join(path + ['datasets', DaxScan.SCAN_GROUP])
            # Verify format of HDF5 file
            if group_name not in source:
                raise KeyError('The HDF5 file does not contain scanning data')

            # Get the group which contains all data
            group = source[group_name]

            # Read and convert data from HDF5 file
            self.keys = [k for k in group.keys() if k != DaxScan.SCAN_PRODUCT_GROUP]
            self.scannables = {k: group[k][()] for k in self.keys}
            group = group[DaxScan.SCAN_PRODUCT_GROUP]  # Switch to group that contains scan points
            self.scan_points = {k: group[k][()] for k in self.keys}

        else:
            raise TypeError('Unsupported source type')


class DaxScanChain:
    """DAX.scan utility class to allow linear chaining of multiple scan ranges.

    Users may use this class within :class:`DaxScan` experiments to create a single scan of disparate ranges.
    The resulting scan will be treated as a single value with a key defined in the :func:`__init__` method.
    As a result, this class must be only used within the :func:`build_scan` function.

    The :func:`add_scan` will allow the scans to appear in the ARTIQ Dashboard. Take care to call the
    function from this class, not from the :class:`DaxScan` experiment class.

    This class must be used as a context, with example code below::

        with DaxScanChain(self, 'key', group='group') as chain:
            chain.add_scan('name', scannable, tooltip='tooltip')
    """

    __in_context: typing.ClassVar[bool] = False  # Treat as a static class variable to ensure no reentrant context

    _dax_scan: DaxScan
    _key: str
    _group: typing.Optional[str]
    _scannables: _SD_T
    _added_scan: bool

    def __init__(self, dax_scan: DaxScan, key: str, *, group: typing.Optional[str] = None):
        """Create a new :class:`DaxScanChain` object.

        :param dax_scan: The :class:`DaxScan` object to which this chain will be added
        :param key: Unique key of the chained scan, used to obtain the value later
        :param group: The argument group name
        """
        assert isinstance(dax_scan, DaxScan), 'Must be given a DaxScan class'
        assert isinstance(key, str), 'Key must be of type str'
        assert isinstance(group, str) or group is None, 'Group must be of type str or None'

        # The DaxScan class and key will be used to add the chained scans into the experiment
        self._dax_scan = dax_scan
        self._key = key
        self._group = group

        # Set default values
        self._scannables = collections.OrderedDict()
        self._added_scan = False

    @host_only
    def add_scan(self, name: str, scannable: Scannable, *, tooltip: typing.Optional[str] = None) -> None:
        """Register a scannable.

        Scans will be chained linearly. The first scan will represent the first range to be scanned over, the second
        scan the second range, etc.

        Note that scans can be reordered using the :func:`set_scan_order` function, but only in the context.
        The order in the ARTIQ dashboard will not change, but the scans will be scanned over in a different order.

        Scannables are normal ARTIQ :class:`Scannable` objects and will appear in the user interface.

        This function can only be called in the :class:`DaxScanChain` context,
        and it may only be used in the :func:`DaxScan.build_scan` function.

        :param name: The name of the argument
        :param scannable: An ARTIQ :class:`Scannable` object
        :param tooltip: The shown tooltip
        """
        assert isinstance(name, str), 'Name must be of type str'
        assert isinstance(tooltip, str) or tooltip is None, 'Tooltip must be of type str or None'

        # Verify this function was called in the DaxScanChain context
        if not DaxScanChain.__in_context:
            raise RuntimeError('add_scan() can only be called in the DaxScanChain context')

        # Verify type of the given scannable
        if not isinstance(scannable, Scannable):
            raise TypeError('The given processor is not a scannable')

        # Verify that names are unique within the group
        if name in self._scannables.keys():
            raise LookupError('Scan names must be unique within a group')

        # Add argument to the ordered dict of scannables
        self._scannables[name] = self._dax_scan.get_argument(name, scannable, group=self._group, tooltip=tooltip)

    def _get_chained_scan(self) -> typing.Sequence[typing.Any]:
        """Get the scan points chained into a single list.

        Create the chained scan object. The values are returned in the same order as provided on the actual run.

        :return: All the scan points chained into a single list
        """
        # Function will only need to run successfully during actual experiment runs, not during the build phase
        return [] if None in self._scannables.values() else [p for s in self._scannables.values() for p in s]

    def __enter__(self) -> DaxScanChain:
        """Enter the scan chain context.

        Normally this function should not be called directly but by the ``with`` statement instead.
        """
        if DaxScanChain.__in_context or self._added_scan:
            raise RuntimeError('DaxScanChain is not reentrant')
        if self._added_scan:
            raise RuntimeError('DaxScanChain cannot be entered twice')

        # Set flags
        DaxScanChain.__in_context = True

        # Must return self to allow setting variables using the with statement
        return self

    def __exit__(self, exc_type: typing.Any, exc_val: typing.Any, exc_tb: typing.Any) -> None:
        """Exit the scan chain context.

        Normally this function should not be called directly but by the ``with`` statement instead.
        """

        # Add all scan points as a static scan
        self._dax_scan.add_static_scan(self._key, self._get_chained_scan())

        # Set flags
        DaxScanChain.__in_context = False
        self._added_scan = True


class DaxScanZip:
    """DAX.scan utility class allows parallel execution of multiple scan ranges with the same length. This
    can be useful, for example, when you want to compare the Raman sideband spectrum of different axes within the
    same period of time.

    Users may use this class within :class:`DaxScan` experiments to create a single scan of tuples of points.
    The resulting scan will be treated as a single value with a key defined in the :func:`__init__` method.
    As a result, this class must be only used within the :func:`build_scan` function.

    The :func:`add_scan` will allow the scans to appear in the ARTIQ Dashboard. Take care to call the
    function from this class, not from the :class:`DaxScan` experiment class.

    This class must be used as a context, with example code below::

        def build_scan(self):
            ...
            with DaxScanZip(self, 'zip_key', group='group') as scan_zip:
                scan_zip.add_scan('name1', scannable, tooltip='tooltip')
                scan_zip.add_scan('name2', scannable, tooltip='tooltip')
            ...

        def run_point(self, point, index):
            ...
            name1, name2 = point.zip_key
            ...
    """

    __in_context: typing.ClassVar[bool] = False  # Treat as a static class variable to ensure no reentrant context

    _dax_scan: DaxScan
    _key: str
    _group: typing.Optional[str]
    _scannables: _SD_T
    _added_scan: bool

    def __init__(self, dax_scan: DaxScan, key: str, *, group: typing.Optional[str] = None):
        """Create a new :class:`DaxScanZip` object.

        :param dax_scan: The :class:`DaxScan` object to which this chain will be added
        :param key: Unique key of the zipped scan, used to obtain the value later
        :param group: The argument group name
        """
        assert isinstance(dax_scan, DaxScan), 'Must be given a DaxScan class'
        assert isinstance(key, str), 'Key must be of type str'
        assert isinstance(group, str) or group is None, 'Group must be of type str or None'

        # The DaxScan class and key will be used to add the zipped scans into the experiment
        self._dax_scan = dax_scan
        self._key = key
        self._group = group

        # Set default values
        self._scannables = collections.OrderedDict()
        self._added_scan = False

    @host_only
    def add_scan(self, name: str, scannable: Scannable, *, tooltip: typing.Optional[str] = None) -> None:
        """Register a scannable.

        Scans will be zipped into a single scan with tuples of scan points.

        Note that scans can be reordered using the :func:`set_scan_order` function, but only in the context.
        The order in the ARTIQ dashboard will not change, but the scans will be scanned over in a different order.

        Scannables are normal ARTIQ :class:`Scannable` objects and will appear in the user interface.

        This function can only be called in the :class:`DaxScanZip` context,
        and it may only be used in the :func:`DaxScan.build_scan` function.

        :param name: The name of the argument
        :param scannable: An ARTIQ :class:`Scannable` object
        :param tooltip: The shown tooltip
        """
        assert isinstance(name, str), 'Name must be of type str'
        assert isinstance(tooltip, str) or tooltip is None, 'Tooltip must be of type str or None'

        # Verify this function was called in the DaxScanZip context
        if not DaxScanZip.__in_context:
            raise RuntimeError('add_scan() can only be called in the DaxScanZip context')

        # Verify type of the given scannable
        if not isinstance(scannable, Scannable):
            raise TypeError('The given processor is not a scannable')

        # Verify that names are unique within the group
        if name in self._scannables.keys():
            raise LookupError('Scan names must be unique within a group')

        # Add argument to the ordered dict of scannables
        self._scannables[name] = self._dax_scan.get_argument(name, scannable, group=self._group, tooltip=tooltip)

    def _get_zipped_scan(self) -> typing.Sequence[typing.Any]:
        """Get the scan points zipped into a single list of tuples.

        Create the zipped scan object. The values are returned in the same order as provided on the actual run.

        :return: All the scan points zipped into a list of tuples
        """
        # Function will only need to run successfully during actual experiment runs, not during the build phase
        return [] if None in self._scannables.values() else list(zip(*self._scannables.values()))

    def __enter__(self) -> DaxScanZip:
        """Enter the scan zip context.

        Normally this function should not be called directly but by the ``with`` statement instead.
        """
        if DaxScanZip.__in_context or self._added_scan:
            raise RuntimeError('DaxScanZip is not reentrant')
        if self._added_scan:
            raise RuntimeError('DaxScanZip cannot be entered twice')

        # Set flags
        DaxScanZip.__in_context = True

        # Must return self to allow setting variables using the with statement
        return self

    def __exit__(self, exc_type: typing.Any, exc_val: typing.Any, exc_tb: typing.Any) -> None:
        """Exit the scan zip context.

        Normally this function should not be called directly but by the ``with`` statement instead.
        """

        # Add all scan points as a static scan
        self._dax_scan.add_static_scan(self._key, self._get_zipped_scan())

        # Set flags
        DaxScanZip.__in_context = False
        self._added_scan = True
