"""Ports: the interfaces agents and nodes depend on.

Domain logic and agents import only these protocols, never LiteLLM, SQLite or the system clock.
Production adapters live in ``underwriting.adapters``; test fakes live in ``tests/fakes``.
"""
