"""Lenia perceive module.

This module implements the perception function for Lenia using FFT-based convolution
with parameterized kernels. Each channel is convolved with its corresponding kernel to
produce a potential field that represents the local neighborhood configuration.
"""

from collections.abc import Callable
from typing import override

import jax
import jax.numpy as jnp
from jax import Array

from cax.core.perceive import Perceive
from cax.utils import safe_divide

from .kernel import (
    LeniaKernelParams,
    exponential_kernel_fn,
    gaussian_kernel_fn,
    polynomial_kernel_fn,
    rectangular_kernel_fn,
)
from .rule import LeniaRuleParams

_KERNEL_FNS = {
    "gaussian": gaussian_kernel_fn,
    "exponential": exponential_kernel_fn,
    "polynomial": polynomial_kernel_fn,
    "rectangular": rectangular_kernel_fn,
}


class LeniaPerceive(Perceive[Array, Array]):
    """Lenia perception.

    Computes the potential field for each kernel by convolving the state with
    parameterized kernels using FFT for efficiency. Each kernel represents a specific
    neighborhood function that can be customized through the rule parameters.
    """

    def __init__(
        self,
        *,
        spatial_dims: tuple[int, ...],
        channel_size: int,
        R: int,
        state_scale: float = 1.0,
        kernel_fn: Callable[[Array, LeniaKernelParams], Array] | None = None,
        rule_params: LeniaRuleParams,
    ):
        """Initialize Lenia perceive.

        Args:
            spatial_dims: Spatial dimensions (e.g., (64, 64) for 2D or (32, 32, 32) for
                3D).
            channel_size: Number of channels.
            R: Space resolution defining the kernel radius. Larger values create wider
                neighborhoods and smoother patterns.
            state_scale: Scaling factor applied to state values.
            kernel_fn: Override the kernel selected by `rule_params.kernel_core`.
            rule_params: Instance of LeniaRuleParams containing kernel and growth
                parameters for each channel.

        """
        self.spatial_dims = spatial_dims
        self.num_spatial_dims = len(spatial_dims)
        self.spatial_axes = tuple(range(self.num_spatial_dims))
        self.channel_size = channel_size
        self.R = R
        self.state_scale = state_scale

        self.reshape_channel_to_kernel = self._reshape_channel_to_kernel(rule_params)

        if kernel_fn is None:
            try:
                kernel_fn = _KERNEL_FNS[rule_params.kernel_core]
            except KeyError as exc:
                raise ValueError(
                    f"Unknown kernel core: {rule_params.kernel_core}"
                ) from exc
        self.kernel_fn = kernel_fn
        self.kernel_fft = self._kernel_fft(rule_params)

    @override
    def __call__(self, state: Array) -> Array:
        """Process the current state to produce a perception.

        Convolves the state with parameterized kernels using FFT to compute the
        neighborhood potential for each kernel. The result represents how much each
        local configuration matches the kernel's target pattern.

        Args:
            state: Array with shape (*spatial_dims, channel_size) representing the
                current state of the system.

        Returns:
            Potential field array with shape (*spatial_dims, num_kernels) representing
            the convolved neighborhood values for each kernel.

        """
        # Compute state fft
        state_fft = jnp.fft.fftn(state, axes=self.spatial_axes)

        # Deaggregate channels for kernel convolution
        state_fft_k = jnp.dot(state_fft, self.reshape_channel_to_kernel)

        # Compute kernel convolution
        U_k = jnp.real(
            jnp.fft.ifftn(self.kernel_fft * state_fft_k, axes=self.spatial_axes)
        )

        return U_k

    def _kernel_fft(self, rule_params: LeniaRuleParams) -> Array:
        """Compute the kernel fft based on the kernel function and rules parameters."""

        # Wrapped integer lags centered at index 0, symmetric for both even and
        # odd spatial dimensions (matching fftfreq * dim without float division error).
        def _wrapped_axis(size: int) -> Array:
            indices = jnp.arange(size)
            return jnp.where(indices < (size + 1) // 2, indices, indices - size)

        axes = [_wrapped_axis(size) for size in self.spatial_dims]
        x = jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=0) / (
            self.state_scale * self.R
        )
        d = jnp.linalg.norm(x, axis=0)

        # Compute kernel
        kernel = jax.vmap(self.kernel_fn, in_axes=(None, 0), out_axes=-1)(
            d, rule_params.kernel_params
        )

        # Normalize kernel
        kernel_sum = jnp.sum(kernel, axis=self.spatial_axes, keepdims=True)
        kernel_normalized = safe_divide(kernel, kernel_sum, where=kernel_sum > 0.0)

        # Compute kernel fft (already centered at index 0)
        kernel_fft = jnp.fft.fftn(kernel_normalized, axes=self.spatial_axes)

        return kernel_fft

    def _reshape_channel_to_kernel(self, rule_params: LeniaRuleParams) -> Array:
        """Compute array to reshape from channel to kernel."""
        return jax.vmap(
            lambda x: jax.nn.one_hot(x, num_classes=self.channel_size), out_axes=1
        )(rule_params.channel_source)
