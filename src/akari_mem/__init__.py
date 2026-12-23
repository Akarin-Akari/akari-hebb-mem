"""Vendored akari-mem knowledge sidecar package.

Strict architectural boundary: ``hebb`` may depend on ``akari_mem`` (or talk to
its HTTP daemon), while ``akari_mem`` MUST NEVER import ``hebb`` or ``ahm``.
"""
