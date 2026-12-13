"""Field operation: what turns the pipeline from a replay into a service.

The research pipeline reads a digital twin. Everything in this package reads
what a node actually sent: a validated frame (`schema`), kept durably
(`store`), from a device that proved who it was (`auth`).
"""
