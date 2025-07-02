import artiq
import typing

__all__ = ['ARTIQ_MAJOR_VERSION', 'number_value_kwargs']

ARTIQ_MAJOR_VERSION: int = int(artiq.__version__[0])
"""The ARTIQ major version number."""


def number_value_kwargs(**kwargs: typing.Any) -> typing.Dict[str, typing.Any]:
    """Keyword-arguments processor for ARTIQ :class:`artiq.language.environment.NumberValue.

    Processes keyword-arguments based on the ARTIQ version.
    """
    if ARTIQ_MAJOR_VERSION >= 8:
        ndecimals = kwargs.pop("ndecimals", None)
        if ndecimals is not None:
            kwargs["precision"] = ndecimals
    else:
        precision = kwargs.pop("precision", None)
        if precision is not None:
            kwargs["ndecimals"] = precision

    # Return kwargs
    return kwargs
