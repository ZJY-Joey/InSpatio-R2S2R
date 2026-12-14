"""Schemas, versions and validation for the contract objects that modules hand over.

Submodules (pydantic v2 and the standard library only; import the one you need):

- ``station``: station geometry, calibration and simulation config (``*_station*/v0``);
- ``world``: ``station.json`` of a world and object asset records (``world_station/v0``,
  ``object_asset/v0``);
- ``dataset``: LeRobot v2.1 ``meta/`` records and the sidecar alignment;
- ``policy``: ``PolicyCard``, the card of a policy package;
- ``collect_assets``: the collect asset schemas (``inspatio.assets/v2``, ``inspatio.mounts/v1``).

See README.md in this directory for what belongs here.
"""
