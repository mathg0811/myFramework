"""Pure numpy operations shared by task models and guardrails (boxes, NMS, affine transforms).

Deterministic functions of their inputs only (DP-7); no I/O, no state, no third-party imports
besides numpy.
"""
