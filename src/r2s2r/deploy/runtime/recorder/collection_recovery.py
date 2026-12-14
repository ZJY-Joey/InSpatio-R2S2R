# Adapted from EVA-Client (Copyright 2026 CoLab, Apache-2.0); modified by InSpatio (2026).
"""Preserve received streams of a rejected collection separately from training episodes.

``archive_unaligned`` writes them; ``load_unaligned`` reads them back as the same raw
batch, so ``r2s2r.deploy.runtime.conversion.recover`` can save the episode once the cause is fixed.
"""

import json
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np

from r2s2r.deploy.runtime.types import CollectionRawBatch, CollectionRawImage, CollectionRawSample


def archive_unaligned(
    parent: Path, batch: CollectionRawBatch, *, reason: str, task: str, fps: float
) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / uuid4().hex
    manifest = dict(
        version=1,
        task=task,
        fps=fps,
        reason=reason,
        start_time=batch.start_time,
        end_time=batch.end_time,
        streams={},
    )
    with tempfile.TemporaryDirectory(dir=parent, prefix=".writing-") as tmp:
        stage = Path(tmp) / "capture"
        stage.mkdir()
        for family, streams in (("images", batch.images), ("vectors", batch.vectors)):
            for key, samples in streams.items():
                if not samples:
                    continue
                stem = f"stream-{len(manifest['streams']):02}"
                metadata = dict(
                    timestamp=np.array([s.timestamp for s in samples], dtype=np.float64)
                )
                if family == "vectors":
                    metadata.update(
                        session=[s.session for s in samples], origin=[s.origin for s in samples]
                    )
                np.savez(stage / f"{stem}.npz", **metadata)
                with (stage / f"{stem}.npy").open("xb") as f:
                    for i, sample in enumerate(samples):
                        raw = sample.value
                        value = (
                            raw.decode() if isinstance(raw, CollectionRawImage) else np.asarray(raw)
                        )
                        if i == 0:
                            shape, dtype = value.shape, value.dtype
                            np.lib.format.write_array_header_2_0(
                                f,
                                dict(
                                    descr=np.lib.format.dtype_to_descr(dtype),
                                    fortran_order=False,
                                    shape=(len(samples), *shape),
                                ),
                            )
                        if value.shape != shape or value.dtype != dtype or dtype.hasobject:
                            raise ValueError(f"{key}: unsupported sample format at {i}")
                        f.write(memoryview(np.ascontiguousarray(value)).cast("B"))
                        if isinstance(raw, CollectionRawImage):
                            raw.release_decoded()
                manifest["streams"][key] = dict(
                    family=family, values=f"{stem}.npy", metadata=f"{stem}.npz", count=len(samples)
                )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2))
        stage.rename(destination)
    return destination


def load_unaligned(archive: Path) -> tuple[CollectionRawBatch, dict]:
    """The raw batch and manifest of one archive. Images stay on disk until decoded."""
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    batch = CollectionRawBatch(start_time=manifest["start_time"], end_time=manifest["end_time"])
    for key, stream in manifest["streams"].items():
        values = np.load(archive / stream["values"], mmap_mode="r")
        with np.load(archive / stream["metadata"]) as metadata:
            stamps = metadata["timestamp"].tolist()
            if stream["family"] == "images":
                batch.images[key] = [
                    CollectionRawSample(
                        stamp, CollectionRawImage(lambda i=i, values=values: np.array(values[i]))
                    )
                    for i, stamp in enumerate(stamps)
                ]
            else:
                batch.vectors[key] = [
                    CollectionRawSample(stamp, np.array(value), str(session), str(origin))
                    for stamp, value, session, origin in zip(
                        stamps, values, metadata["session"], metadata["origin"], strict=True
                    )
                ]
    return batch, manifest
