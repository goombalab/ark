"""Storage overlap checks shared by Ark cache packing and recurrent decode."""

import math


def overlapping_layout(x):
    # A sufficient non-overlap proof, including slices of larger cache buffers.
    extent = 1
    for stride, size in sorted(zip(x.stride(), x.shape)):
        if size <= 1:
            continue
        if stride < extent:
            return True
        extent += (size - 1) * stride
    return False


def overlapping_pair(outputs, inputs=()):
    """Return the first conflicting index pair involving a destination."""
    spans = []
    # Read each allocation range once. Only intersecting ranges need view arithmetic.
    for i, tensor in enumerate((*outputs, *inputs)):
        storage = tensor.untyped_storage()
        start = storage.data_ptr()
        end = start + storage.nbytes()
        for j, (lo, hi) in enumerate(spans):
            if start < hi and lo < end and may_overlap(outputs[j], tensor):
                return j, i
        if i < len(outputs):
            spans.append((start, end))
    return None


def may_overlap(x, y):
    """Prove disjoint byte ranges even when views share an allocation."""
    if x.device != y.device or not x.numel() or not y.numel():
        return False

    def bounds(t):
        # DLPack can wrap the same address in independent Storage objects.
        address = t.data_ptr()
        if t.is_contiguous():
            return address, address + t.nbytes
        lo = hi = 0
        for size, stride in zip(t.shape, t.stride()):
            extent = (size - 1) * stride
            lo += min(0, extent)
            hi += max(0, extent)
        return address + lo * t.element_size(), address + (hi + 1) * t.element_size()

    xlo, xhi = bounds(x)
    ylo, yhi = bounds(y)
    if xlo >= yhi or ylo >= xhi:
        return False
    # Interleaved views (e.g. even and odd columns) can have overlapping
    # bounding ranges but disjoint byte residues modulo their common stride.
    step = math.gcd(*(stride * tensor.element_size()
                      for tensor in (x, y)
                      for size, stride in zip(tensor.shape, tensor.stride()) if size > 1))
    if step >= max(x.element_size(), y.element_size()):
        delta = (xlo - ylo) % step
        if delta >= y.element_size() and delta + x.element_size() <= step:
            return False
    return True
