"""Support for renamed arguments: the old name keeps working, with a warning."""

import warnings

_UNSET = object()


def renamed(owner: str, old: str, new: str, old_value, new_value, default):
    """The value to use for argument ``new`` when the caller may have passed it
    under its old name ``old``. Passing ``old`` warns; passing both raises."""
    if old_value is _UNSET:
        return default if new_value is _UNSET else new_value
    if new_value is not _UNSET:
        raise TypeError(f"{owner}: pass {new!r} only; {old!r} is its old name.")
    warn_renamed(owner, old, new, stacklevel=4)
    return old_value


def warn_renamed(owner: str, old: str, new: str, stacklevel: int = 3):
    warnings.warn(
        f"{owner}.{old} is renamed to {new}; the old name will be removed in a future release.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def renamed_property(owner: str, old: str, new: str) -> property:
    """A property ``old`` that reads and writes attribute ``new``, with a warning."""

    def get(self):
        warn_renamed(owner, old, new)
        return getattr(self, new)

    def set_(self, value):
        warn_renamed(owner, old, new)
        setattr(self, new, value)

    return property(get, set_, doc=f"Deprecated alias of ``{new}``.")
