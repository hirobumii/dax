import typing
import numpy as np

from dax.experiment import *
from dax.modules.hist_context import HistogramAnalyzer
from dax.util.ccb import get_ccb_tool

__all__ = ['CoolContext', 'CoolContextError']


class CoolContextError(RuntimeError):
    """Class for cool context errors."""
    pass


class CoolContext(DaxModule):
    """Simple context class for managing PMT histogram data from cooling.

    This module can be used as a sub-module of a service providing cooling functions with state monitoring abilities.
    State monitoring during cooling can be useful for example to verify ion presence.
    Compared to :class:`dax.modules.hist_context.HistogramContext`, this module is a lighter and simpler version that
    does not archive data.
    The CoolContext object can directly be passed to the user which can use it as a context
    or call its additional functions.

    Note that the cool context requires a :class:`DetectionInterface` in your system.
    """

    HISTOGRAM_PLOT_KEY_FORMAT: typing.ClassVar[str] = 'plot.{base}.cool_context.histogram'
    """Dataset name for plotting latest histogram."""
    HISTOGRAM_PLOT_NAME: typing.ClassVar[str] = 'histogram'
    """Name of the histogram plot applet."""

    MEAN_COUNT_PLOT_KEY_FORMAT: typing.ClassVar[str] = 'plot.{base}.cool_context.mean_count'
    """Dataset name for plotting latest mean count graph."""
    STDEV_COUNT_PLOT_KEY_FORMAT: typing.ClassVar[str] = 'plot.{base}.cool_context.stdev_count'
    """Dataset name for plotting standard deviation on latest mean count graph."""
    MEAN_COUNT_PLOT_NAME: typing.ClassVar[str] = 'mean count'
    """Name of the mean count plot applet."""

    PLOT_GROUP_FORMAT: typing.ClassVar[str] = '{base}.cool_context'
    """Group to which the plot applets belong."""

    _in_context: np.int32
    _buffer: typing.List[typing.Sequence[int]]
    _first_close: bool
    _plot_base_key: str
    _plot_group_base_key: str
    _histogram_plot_key: str
    _mean_count_plot_key: str
    _stdev_count_plot_key: str
    _plot_group: str

    def build(self, *,  # type: ignore[override]
              plot_base_key: str = 'dax',
              plot_group_base_key: typing.Optional[str] = None
              ) -> None:
        """Build the cool context module.

        The plot base key can be used to group plot datasets and applets as desired.
        The base keys are formatted with the ARTIQ ``scheduler`` object which allows users to
        add experiment-specific information in the base keys.

        By default, plot datasets and applets both are reused. Examples of common settings include:

         - Reuse plot datasets and applets (default)
         - Create unique plot datasets and applets based on the experiment RID:
           ``plot_base_key="{scheduler.rid}"``
         - Create unique plot datasets based on the experiment RID but reuse applets:
           ``plot_base_key="{scheduler.rid}", plot_group_base_key=""``

        :param plot_base_key: Base key for plot dataset keys
        :param plot_group_base_key: Base key for the plot group, same as ``plot_base_key`` if :const:`None`
        """
        assert isinstance(plot_base_key, str), 'Plot base key must be of type str'
        assert isinstance(plot_group_base_key, str) or plot_group_base_key is None, \
            'Plot group base key must be None or of type str'

        # Get CCB tool
        self._ccb = get_ccb_tool(self)
        # Get scheduler
        self._scheduler = self.get_device('scheduler')

        # By default we are not in context
        self._in_context = np.int32(0)
        # The count buffer (buffer appending is a bit faster than dict operations)
        self._buffer = []
        # Flag for the first call to close()
        self._first_close = True

        # Store plot base key
        self._plot_base_key = plot_base_key
        # Store plot group base key
        self._plot_group_base_key = plot_base_key if plot_group_base_key is None else plot_group_base_key

    def init(self) -> None:
        # Generate plot keys
        base: str = self._plot_base_key.format(scheduler=self._scheduler)
        self._histogram_plot_key = self.HISTOGRAM_PLOT_KEY_FORMAT.format(base=base)
        self._mean_count_plot_key = self.MEAN_COUNT_PLOT_KEY_FORMAT.format(base=base)
        self._stdev_count_plot_key = self.STDEV_COUNT_PLOT_KEY_FORMAT.format(base=base)
        # Generate applet plot group
        base = self._plot_group_base_key.format(scheduler=self._scheduler)
        self._plot_group = self.PLOT_GROUP_FORMAT.format(base=base)

    def post_init(self) -> None:
        pass

    """Data handling functions"""

    @portable
    def in_context(self) -> TBool:
        """True if we are in context."""
        return bool(self._in_context)

    @rpc(flags={'async'})
    def append(self, data):  # type: (typing.Sequence[int]) -> None
        """Append PMT data to the histogram (async RPC).

        This function is intended to be fast to allow high input data throughput.
        No type checking is performed on the data.

        :param data: A list of ints representing the PMT counts (i.e. integers) of different ions
        :raises CoolContextError: Raised if called outside the cool context
        """
        if not self._in_context:
            # Called out of context
            raise CoolContextError('append() can only be called inside the cool context')

        # Append the given element to the buffer
        self._buffer.append(data)

    @rpc(flags={'async'})
    def open(self):  # type: () -> None
        """Open the cool context.

        Opening the cool context will clear the buffer and prepare the context for receiving data.

        This function can be used to manually enter the cool context.
        We strongly recommend to use the ``with`` statement instead.

        :raises CoolContextError: Raised if the context was already entered (context is non-reentrant)
        """

        if self._in_context:
            # Prevent context reentry
            raise CoolContextError('The cool context is non-reentrant')

        # Create a new buffer (clearing it might result in data loss due to how the dataset manager works)
        self._buffer = []
        # Increment in context counter
        self._in_context += 1

    @rpc(flags={'async'})
    def close(self):  # type: () -> None
        """Close the cool context.

        This function can be used to manually exit the cool context.
        We strongly recommend to use the ``with`` statement instead.

        :raises CoolContextError: Raised if the cool context was not entered
        """

        if not self._in_context:
            # Called exit out of context
            raise CoolContextError('The exit function can only be called after entering the cool context')

        if self._first_close:
            # Prepare the plot datasets by clearing them
            self.clear_mean_count_plot()
            # Clear flag
            self._first_close = False

        if len(self._buffer):
            # Check consistency of data in the buffer
            if any(len(b) != len(self._buffer[0]) for b in self._buffer):
                raise ValueError('Data in the buffer is ragged')
            if len(self._buffer[0]) == 0:
                raise ValueError('Data elements in the buffer are empty')

            # Transform buffer data to pack counts per ion and convert into histograms
            histograms: typing.Sequence[typing.Counter[int]] = HistogramAnalyzer.raw_to_histograms(self._buffer)

            # Flatten dict-like histograms to uniformly-sized list-style histograms
            max_count: int = max(max(h) for h in histograms)
            flat_histograms = [HistogramAnalyzer.counter_to_ndarray(h, max_count=max_count) for h in histograms]
            # Write result to histogram plotting dataset
            self.set_dataset(self._histogram_plot_key, flat_histograms, broadcast=True, archive=False)

            # Calculate count mean and standard deviation per histogram
            mean_stdev_counts = np.asarray([HistogramAnalyzer.histogram_to_mean_stdev_count(h) for h in histograms],
                                           dtype=np.float_)
            # Transpose data and unpack
            mean_counts, stdev_counts = mean_stdev_counts.transpose()
            # Append results to count mean and standard deviation plotting datasets
            self.append_to_dataset(self._mean_count_plot_key, mean_counts)
            self.append_to_dataset(self._stdev_count_plot_key, stdev_counts)

        # Update context counter
        self._in_context -= 1

    @portable
    def __enter__(self):  # type: () -> None
        """Enter the cool context (see :func:`open`)."""
        self.open()

    @portable  # noqa:ATQ306
    def __exit__(self, exc_type, exc_val, exc_tb):  # type: (typing.Any, typing.Any, typing.Any) -> None  # noqa:ATQ306
        """Exit the cool context (see :func:`close`)."""
        self.close()

    """Applet plotting functions"""

    @rpc(flags={'async'})
    def plot_histogram(self, **kwargs):  # type: (typing.Any) -> None
        """Open the applet that shows a plot of the latest histogram.

        This function can only be called after the module is initialized.

        :param kwargs: Extra keyword arguments for the plot
        """

        # Set default arguments
        kwargs.setdefault('x_label', 'Number of cool counts')
        kwargs.setdefault('y_label', 'Frequency')
        kwargs.setdefault('title', f'RID {self._scheduler.rid}')
        # Plot
        self._ccb.plot_hist_multi(self.HISTOGRAM_PLOT_NAME, self._histogram_plot_key, group=self._plot_group, **kwargs)

    @rpc(flags={'async'})
    def plot_mean_count(self, **kwargs):  # type: (typing.Any) -> None
        """Open the applet that shows a plot of mean count per histogram.

        This function can only be called after the module is initialized.

        :param kwargs: Extra keyword arguments for the plot
        """

        # Set defaults
        kwargs.setdefault('y_label', 'Mean cool counts')
        kwargs.setdefault('title', f'RID {self._scheduler.rid}')
        # Plot
        self._ccb.plot_xy_multi(self.MEAN_COUNT_PLOT_NAME, self._mean_count_plot_key,
                                error=self._stdev_count_plot_key, group=self._plot_group, **kwargs)

    @rpc(flags={'async'})
    def clear_mean_count_plot(self):  # type: () -> None
        """Clear the mean count plot.

        This function can only be called after the module is initialized.
        """
        # Set the mean/stdev count datasets to empty lists
        self.set_dataset(self._mean_count_plot_key, [], broadcast=True, archive=False)
        self.set_dataset(self._stdev_count_plot_key, [], broadcast=True, archive=False)

    @rpc(flags={'async'})
    def disable_histogram_plot(self):  # type: () -> None
        """Close the histogram plot.

        This function can only be called after the module is initialized.
        """
        self._ccb.disable_applet(self.HISTOGRAM_PLOT_NAME, self._plot_group)

    @rpc(flags={'async'})
    def disable_mean_count_plot(self):  # type: () -> None
        """Close the mean count plot.

        This function can only be called after the module is initialized.
        """
        self._ccb.disable_applet(self.MEAN_COUNT_PLOT_NAME, self._plot_group)

    @rpc(flags={'async'})
    def disable_all_plots(self):  # type: () -> None
        """Close all cool context plots.

        This function can only be called after the module is initialized.
        """
        self._ccb.disable_applet_group(self._plot_group)
