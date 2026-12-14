"""Geophysical corrections and formal-error scaling."""

from .error_scaling import scale_formal_error
from .gia_signal import correct_for_gia, gia_correction_url_file
from .low_degrees import replace_low_degrees, tn_correction_url_file

__all__ = [
    "correct_for_gia",
    "gia_correction_url_file",
    "replace_low_degrees",
    "tn_correction_url_file",
    "scale_formal_error",
]
