"""Physical and mathematical constants matching Fortran constants.f90."""

import torch
import math

# Use double precision to match Fortran real64
DTYPE = torch.float64
CDTYPE = torch.complex128

# Mathematical constants - computed exactly as in Fortran
pi = 4.0 * math.atan(1.0)
sq4pi = math.sqrt(4.0 * pi)
osq4pi = 1.0 / sq4pi

# Numeric constants
one = 1.0
two = 2.0
three = 3.0
four = 4.0
half = 0.5
third = one / three

# Complex constants
zero = complex(0.0, 0.0)
ci = complex(0.0, 1.0)  # imaginary unit

# Trigonometric constants
sin36 = math.sin(36.0 * pi / 180.0)
sin60 = 0.5 * math.sqrt(3.0)
sin72 = math.sin(72.0 * pi / 180.0)
cos36 = math.cos(36.0 * pi / 180.0)
cos72 = math.cos(72.0 * pi / 180.0)
