"""Optional calibration metadata kept separate from pure theory."""


def interval(theoretical, relative_error=0.0):
    if relative_error < 0:
        raise ValueError("relative error must be nonnegative")
    return dict(
        value=theoretical,
        lower=theoretical * (1 - relative_error),
        upper=theoretical * (1 + relative_error),
        relative_error=relative_error,
        source="theoretical" if not relative_error else "calibrated",
    )
