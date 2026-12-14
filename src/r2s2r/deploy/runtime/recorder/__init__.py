# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Episode recording — persists each inference run as one LeRobot v2.1 episode.

Modules:
    episode     EpisodeLogger (parquet main table + debug sidecars + mp4 video)
    collection  CollectionEpisodeWriter (teleop collection episodes)
"""
