"""Physics-based stand-ins for hardware that does not exist yet.

The digital twin's sensor model is a gain, an offset and a humidity exponent.
Real optical particle counters misbehave in ways those three numbers cannot
express: a particle's scattered light depends on its refractive index as well as
its size, so dust, soot and sulphate of the same diameter land in different
bins, and humidity changes both a particle's size and its refractive index.

This package simulates that, using Mie theory (the exact solution for light
scattering by a sphere), so the pipeline can be tested against a sensor whose
errors have a physical origin rather than the ones it was fitted on.
"""
