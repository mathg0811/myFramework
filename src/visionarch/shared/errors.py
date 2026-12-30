"""Shared error types, grouped by what the caller can do about them."""


class VisionArchError(Exception):
    """Base class of every error that crosses a module boundary."""


class InvalidInputError(VisionArchError):
    """The caller passed a value outside the contract. Stop: retrying cannot help."""


class ContractViolationError(VisionArchError):
    """An implementation broke its own contract. Stop: this is a bug."""


class DependencyUnavailableError(VisionArchError):
    """A required runtime, device, or service cannot start. Stop, or switch to another one."""


class DependencyTimeoutError(VisionArchError):
    """An adapter call missed its deadline. Retry or degrade."""


class DependencyFailureError(VisionArchError):
    """An adapter call failed for a transient reason. Retry or degrade."""


class InvalidOutputError(VisionArchError):
    """A model produced NaN or infinity. Degrade: the same input fails again."""
