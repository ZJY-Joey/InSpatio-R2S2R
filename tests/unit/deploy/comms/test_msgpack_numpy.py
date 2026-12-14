"""The msgpack encoding of numpy arrays (r2s2r.deploy.core.msgpack_numpy, from
openpi-client): values round-trip with their shape and dtype. Cases after openpi-client's own
msgpack_numpy_test.py."""

from __future__ import annotations

import msgpack
import numpy as np
import pytest

from r2s2r.deploy.core import msgpack_numpy


def _check(expected, actual):
    if isinstance(expected, dict):
        assert set(expected) == set(actual)
        for key, value in expected.items():
            _check(value, actual[key])
    elif isinstance(expected, list):
        assert len(expected) == len(actual)
        for value, got in zip(expected, actual, strict=True):
            _check(value, got)
    elif isinstance(expected, np.ndarray):
        assert expected.shape == actual.shape and expected.dtype == actual.dtype
        assert np.array_equal(expected, actual, equal_nan=expected.dtype.kind == "f")
    elif isinstance(expected, np.str_):
        # np.str_ subclasses str, so msgpack encodes it as a native str (matching openpi-client).
        assert expected == actual and type(actual) is str
    else:
        assert expected == actual and type(expected) is type(actual)


@pytest.mark.parametrize(
    "data",
    [
        1,
        1.0,
        "hello",
        np.bool_(True),
        np.array([1, 2, 3])[0],
        np.str_("asdf"),
        [1, 2, 3],
        {"key": "value"},
        {"key": [1, 2, 3]},
        np.array(1.0),
        np.array([1, 2, 3], dtype=np.int32),
        np.array(["asdf", "qwer"]),
        np.array([True, False]),
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=np.int16),
        np.array([np.nan, np.inf, -np.inf]),
        {"arr": np.array([1, 2, 3]), "nested": {"arr": np.array([4, 5, 6])}},
        [np.array([1, 2]), np.array([3, 4])],
        np.zeros((3, 4, 5), dtype=np.float32),
        np.ones((2, 3), dtype=np.float64),
    ],
)
def test_values_round_trip_with_their_shape_and_dtype(data):
    _check(data, msgpack_numpy.unpackb(msgpack_numpy.packb(data)))


def test_the_packer_and_the_encoding_of_an_array():
    packed = msgpack_numpy.Packer().pack({"actions": np.arange(6, dtype=np.float32).reshape(2, 3)})
    assert packed == msgpack_numpy.packb({"actions": np.arange(6, dtype=np.float32).reshape(2, 3)})
    raw = msgpack.unpackb(packed)  # what a reader without the numpy hook sees
    assert raw["actions"][b"__ndarray__"] is True and raw["actions"][b"dtype"] == "<f4"


def test_object_arrays_are_refused_rather_than_pickled():
    with pytest.raises(ValueError, match="Unsupported dtype"):
        msgpack_numpy.packb(np.array([object()], dtype=object))
