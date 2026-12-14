"""Closed-loop policy evaluation in the collection simulation (`r2s2r eval`).

The collection task is reused as it is (scene, assets, layouts, randomization); the expert is
replaced by a policy behind a policy server, connected through the station's own client, and the
success check by the task's evaluation check. See README.md in this directory.
"""
