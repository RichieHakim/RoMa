from typing import Literal
import sys
import warnings
import torch
import torch.nn.functional as F


def resolve_use_custom_corr(use_custom_corr: bool) -> bool:
    """
    Decide whether the fused local-correlation kernel can actually be used here,
    warning with the reason when a caller asked for it and it is unavailable.

    Three things can rule it out. The kernel is Linux-only; it lives in the
    separate `fused-local-corr` distribution, which is an optional extra, so a
    Linux user who installed romatch without that extra has no `local_corr`
    module to import; and even when installed it is a compiled extension linked
    against the CUDA runtime, so it fails to load on a machine without CUDA
    libraries (`ImportError: libcudart.so.12: cannot open shared object file`).
    Checking only the platform (as this code used to) lets the last two through,
    and they surface as an ImportError four frames down inside the matcher, at
    match time rather than at construction.

    Args:
        use_custom_corr (bool):
            Whether the caller wants the fused kernel.

    Returns:
        (bool):
            ``use_custom_corr``, downgraded to ``False`` if it is unavailable.
    """
    if not use_custom_corr:
        return False
    if sys.platform != "linux":
        warnings.warn(
            "Local correlation is only supported on Linux; setting use_custom_corr to False."
        )
        return False
    try:
        import local_corr  # noqa: F401
    except ImportError as e:
        ## The reason matters and the two cases need different fixes: not
        ## installed (add the extra) vs installed but unloadable (missing CUDA
        ## runtime). Reporting only "not installed" sends people the wrong way.
        warnings.warn(
            f"The fused local correlation kernel could not be loaded, so "
            f"use_custom_corr is being set to False. Reason: {e}. It is provided "
            f"by the 'fused-local-corr' extra (pip install "
            f"romatch_roicat[fused-local-corr]) and requires x86_64 Linux with "
            f"the CUDA runtime libraries available."
        )
        return False
    return True


def local_corr_wrapper(
    feature0: torch.Tensor,
    feature1: torch.Tensor,
    coords: torch.Tensor,
    local_window: torch.Tensor,
    B,
    K,
    c,
    r,
    h,
    w,
    device,
    padding_mode="zeros",
    sample_mode: Literal["bilinear", "nearest"] = "bilinear",
    dtype=torch.float32,
):
    import local_corr
    assert padding_mode == "zeros"
    warp = (coords[..., None, :] + local_window[:, None, None]).reshape(B, h * w, K, 2)
    corr = (
        local_corr.local_corr(
            feature0.reshape(B, c, h * w).permute(0, 2, 1).float() / (c**0.5),
            feature1.permute(0, 2, 3, 1).clone().detach().float(),
            warp.clone().detach(),
            mode=sample_mode,
            normalized_coords=True,
        )
        .permute(0, 2, 1)
        .reshape(B, K, h, w)
    )
    return corr, warp


def shitty_native_torch_local_corr(
    feature0,
    feature1,
    warp,
    local_window,
    B,
    K,
    c,
    r,
    h,
    w,
    device,
    padding_mode="zeros",
    sample_mode="bilinear",
    dtype=torch.float32,
):
    corr = torch.empty((B, K, h, w), device=device, dtype=dtype)
    for _ in range(B):
        with torch.no_grad():
            local_window_coords = (
                warp[_, :, :, None] + local_window[:, None, None]
            ).reshape(1, h, w * K, 2)
            window_feature = F.grid_sample(
                feature1[_ : _ + 1],
                local_window_coords,
                padding_mode=padding_mode,
                align_corners=False,
                mode=sample_mode,  #
            )
            window_feature = window_feature.reshape(c, h, w, K)
        corr[_] = (
            (feature0[_, ..., None] / (c**0.5) * window_feature)
            .sum(dim=0)
            .permute(2, 0, 1)
        )
    return corr, None


def local_correlation(
    feature0: torch.Tensor,  # (B x C x H x W)
    feature1: torch.Tensor,  # (B x C x H x W)
    local_radius: int,
    warp: torch.Tensor,  # (B x 2 x H x W)
    *,
    use_custom_corr: bool,
    padding_mode="zeros",
    sample_mode: Literal["bilinear", "nearest"] = "bilinear",
):
    r = local_radius
    K = (2 * r + 1) ** 2
    B, c, h, w = feature0.size()
    warp = warp.permute(0, 2, 3, 1)
    device = feature0.device
    dtype = feature0.dtype
    local_window = torch.meshgrid(
        [
            torch.linspace(
                -2 * local_radius / h, 2 * local_radius / h, 2 * r + 1, device=device
            ),
            torch.linspace(
                -2 * local_radius / w, 2 * local_radius / w, 2 * r + 1, device=device
            ),
        ],
        indexing="ij",
    )
    local_window = (
        torch.stack((local_window[1], local_window[0]), dim=-1)[None]
        .expand(1, 2 * r + 1, 2 * r + 1, 2)
        .reshape(1, K, 2)
    )
    if not use_custom_corr:
        corr, corr_coords = shitty_native_torch_local_corr(
            feature0,
            feature1,
            warp,
            local_window,
            B,
            K,
            c,
            r,
            h,
            w,
            device,
            padding_mode,
            sample_mode,
            dtype,
        )
    else:
        corr, corr_coords = local_corr_wrapper(
            feature0,
            feature1,
            warp,
            local_window,
            B,
            K,
            c,
            r,
            h,
            w,
            device,
            padding_mode,
            sample_mode,
            dtype,
        )
    return corr