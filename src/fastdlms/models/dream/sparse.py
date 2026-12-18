#!/usr/bin/env python3
"""Functional cache-position updates retained from the ES-dLLM-inspired prototype.

See licenses/ES-dLLM.txt for the upstream MIT notice."""

import mlx.core as mx


def scatter_positions(destination, values, positions, axis):
    shape = [1] * values.ndim
    shape[axis] = positions.size
    indices = mx.broadcast_to(positions.reshape(shape), values.shape)
    return mx.put_along_axis(destination, indices, values, axis=axis)
