"""Internal device/dtype transfer helpers."""

from __future__ import annotations

import torch


def parse_to_args(
    *args,
    device: torch.device | str | int | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[torch.device | None, torch.dtype | None]:
    """Parse PyTorch-style ``.to(...)`` positional and keyword arguments.

    Supports ``.to(device)``, ``.to(dtype)``, ``.to(device, dtype)``,
    ``.to(tensor)``, and ``.to(device=..., dtype=...)``.
    """
    if len(args) > 2:
        raise TypeError(f"to() takes at most 2 positional arguments ({len(args)} given)")

    parsed_device = torch.device(device) if device is not None else None
    parsed_dtype = dtype

    if len(args) == 1:
        arg = args[0]
        if isinstance(arg, torch.Tensor):
            if parsed_device is not None or parsed_dtype is not None:
                raise TypeError("Cannot pass both a tensor and device/dtype to to()")
            parsed_device = arg.device
            parsed_dtype = arg.dtype
        elif isinstance(arg, torch.dtype):
            if parsed_dtype is not None:
                raise TypeError("dtype specified multiple times in to()")
            parsed_dtype = arg
        elif isinstance(arg, (torch.device, str, int)):
            if parsed_device is not None:
                raise TypeError("device specified multiple times in to()")
            parsed_device = torch.device(arg)
        else:
            raise TypeError(
                f"Expected torch.device, str, int, torch.dtype, or torch.Tensor, "
                f"got {type(arg).__name__}"
            )
    elif len(args) == 2:
        dev_arg, dtype_arg = args
        if parsed_device is not None or parsed_dtype is not None:
            raise TypeError("device/dtype specified multiple times in to()")
        if not isinstance(dev_arg, (torch.device, str, int)):
            raise TypeError(
                f"First positional argument must be a device, got {type(dev_arg).__name__}"
            )
        if not isinstance(dtype_arg, torch.dtype):
            raise TypeError(
                f"Second positional argument must be a torch.dtype, got {type(dtype_arg).__name__}"
            )
        parsed_device = torch.device(dev_arg)
        parsed_dtype = dtype_arg

    return parsed_device, parsed_dtype


def same_device(a: torch.device, b: torch.device) -> bool:
    """Return True if ``a`` and ``b`` refer to the same physical device.

    Treats ``torch.device("cuda")`` (index ``None``) as matching the current
    CUDA device (e.g. ``torch.device("cuda:0")``), matching PyTorch's semantics
    for ``torch.Generator(device="cuda")``.
    """
    if a == b:
        return True
    if a.type != b.type:
        return False
    if a.type == "cpu":
        return True
    idx_a = a.index if a.index is not None else (
        torch.cuda.current_device() if a.type == "cuda" and torch.cuda.is_available() else 0
    )
    idx_b = b.index if b.index is not None else (
        torch.cuda.current_device() if b.type == "cuda" and torch.cuda.is_available() else 0
    )
    return idx_a == idx_b


def move_tensor(
    tensor: torch.Tensor | None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Move ``tensor`` to ``(device, dtype)`` if not ``None`` and not already matching."""
    if tensor is None:
        return None
    if (device is None or same_device(tensor.device, device)) and (
        dtype is None or tensor.dtype == dtype
    ):
        return tensor
    return tensor.to(device=device, dtype=dtype)


def move_generator(
    generator: torch.Generator,
    device: torch.device | None,
) -> torch.Generator:
    """Return a generator on ``device``, deterministically seeded from ``generator`` if moved."""
    if device is None or same_device(generator.device, device):
        return generator
    seed = int(
        torch.randint(
            0,
            2**63 - 1,
            (1,),
            generator=generator,
            device=generator.device,
        ).item()
    )
    return torch.Generator(device=device).manual_seed(seed)
