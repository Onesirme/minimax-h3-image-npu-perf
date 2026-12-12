"""Request-local ping-pong staging for frozen, pinned TP encoder layers."""
from contextvars import ContextVar
from functools import wraps

import torch

_pending = ContextVar("h3_encoder_copies", default=None)


class TwoSlots:
    """Both slots belong to the compute stream; the copy stream borrows them."""
    def __init__(self, layers, stream):
        self.layers = layers
        self.copy_stream = stream
        self.compute = None
        self.slots = []
        self.next_index = 0
        self.ready = None

    def start(self, device):
        self.compute = torch.npu.current_stream(device)
        host = self.layers[0].packed[0]
        n = max(layer.packed[0].numel() for layer in self.layers)
        self.slots = [torch.empty(n, dtype=host.dtype, device=device) for _ in range(2)]
        # Protect against the allocator reusing a previous tensor's storage.
        self.copy_stream.wait_stream(self.compute)
        self.submit(0)

    def submit(self, index):
        host = self.layers[index].packed[0]
        slot = self.slots[index % 2]
        # When reusing slot i-2, its last consumer is already queued on compute.
        # Do not wait for layer i-1 here: that is the work we overlap.
        if index >= 2:
            self.copy_stream.wait_stream(self.compute)
        with torch.npu.stream(self.copy_stream):
            slot[:host.numel()].copy_(host, non_blocking=True)
            self.ready = torch.npu.Event()
            self.ready.record()

    def take(self, layer, device):
        i = self.next_index
        if self.layers[i] is not layer:
            raise RuntimeError("unexpected TP2 encoder layer order")
        if i == 0:
            self.start(device)
        ready = self.ready
        if i + 1 < len(self.layers):
            self.submit(i + 1)
        self.compute.wait_event(ready)
        self.next_index += 1
        slot = self.slots[i % 2]
        return {name: slot[a:b].view(shape) for name, a, b, shape in layer.packed[1]}

    def finish(self):
        # Also cover exceptions after queuing the lookahead copy.
        if self.compute is not None:
            self.compute.wait_stream(self.copy_stream)


def take_if_active(layer, device):
    state = _pending.get()
    return None if state is None else state.take(layer, device)


def enable_prefetch(text, count, device):
    layers = tuple(text.layers[:count])
    if (count < 2 or any(layer.packed is None or not layer.packed[0].is_pinned() for layer in layers)
            or len({layer.packed[0].dtype for layer in layers}) != 1):
        print("[H3] prefetch disabled: need two or more packed pinned layers with one dtype", flush=True)
        return
    stream = torch.npu.Stream(device=device)
    native = text.forward

    @wraps(native)
    def forward(*args, **kwargs):
        state = TwoSlots(layers, stream)
        token = _pending.set(state)
        try:
            return native(*args, **kwargs)
        finally:
            _pending.reset(token)
            state.finish()
    text.forward = forward
    print(f"[H3] two-slot H2D prefetch layers={count}", flush=True)
