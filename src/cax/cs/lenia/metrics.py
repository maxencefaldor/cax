"""Metrics for Lenia.

Computes spatial statistics of a Lenia state on a toroidal grid using circular
statistics. These metrics drive fitness evaluation, degeneration detection, and state
centering in quality-diversity search loops.
"""

import jax.numpy as jnp
from jax import Array

from cax.utils import safe_divide, safe_norm


def metrics_fn(state: Array, *, R: int) -> dict[str, Array]:
    """Compute spatial statistics of a Lenia state on a toroidal grid.

    Uses circular statistics (mean resultant length) to compute center of mass and
    spatial concentration. The concentration measures how localized the mass
    distribution is on the torus (1 = point mass, 0 = uniform), computed as the product
    of per-axis mean resultant lengths.

    Args:
        state: Lenia state array with shape `(*spatial_dims, channel_size)`.
        R: Kernel radius in grid units.

    Returns:
        Dictionary containing mass, center of mass, and concentration.

    """
    spatial_dims = state.shape[:-1]
    num_spatial_dims = len(spatial_dims)

    # Per-cell mass (sum over channels) and total mass in grid units
    mass_grid = jnp.sum(state, axis=-1)
    total_mass_grid = jnp.sum(mass_grid)
    mass = total_mass_grid / (R**num_spatial_dims)

    # Circular statistics per spatial dimension
    center_of_mass_grid_list: list[Array] = []
    concentration_list: list[Array] = []
    for i, spatial_dim in enumerate(spatial_dims):
        # Project mass distribution onto axis i
        axes_to_sum = tuple(j for j in range(num_spatial_dims) if j != i)
        mass_i = jnp.sum(mass_grid, axis=axes_to_sum)

        # Circular resultant: treats the axis as a periodic domain [0, 2*pi)
        angles = 2 * jnp.pi * jnp.arange(spatial_dim) / spatial_dim
        resultant = jnp.sum(mass_i * jnp.exp(1j * angles))
        resultant_vector = jnp.stack(
            [jnp.real(resultant), jnp.imag(resultant)], axis=-1
        )

        # Center of mass: argument of resultant mapped back to grid coordinates.
        # Double-where keeps angle's gradient finite when resultant vanishes
        # (extinct or uniform grid).
        has_resultant = jnp.sum(jnp.square(resultant_vector)) > 0.0
        safe_real = jnp.where(has_resultant, jnp.real(resultant), 1.0)
        safe_imaginary = jnp.where(has_resultant, jnp.imag(resultant), 0.0)
        angle = jnp.arctan2(safe_imaginary, safe_real)
        center_i = (angle % (2 * jnp.pi)) / (2 * jnp.pi) * spatial_dim
        center_of_mass_grid_list.append(center_i)

        # Concentration: mean resultant length (1 = point mass, 0 = uniform or extinct)
        resultant_length = safe_norm(resultant_vector)
        concentration_list.append(
            safe_divide(resultant_length, total_mass_grid, where=total_mass_grid > 0.0)
        )

    center_of_mass_grid = jnp.array(center_of_mass_grid_list)
    concentration = jnp.prod(jnp.array(concentration_list))

    # Center of mass in physical units
    center_of_mass = center_of_mass_grid / R

    return {
        "mass": mass,
        "mass_grid": mass_grid,
        "center_of_mass": center_of_mass,
        "center_of_mass_grid": center_of_mass_grid,
        "concentration": concentration,
    }


def center_state(state: Array, *, R: int) -> Array:
    """Center a Lenia state on its center of mass assuming toroidal topology.

    Uses the circular mean to find the center of mass in each spatial dimension,
    then rolls the nearest grid cell to the midpoint of each axis.

    Args:
        state: Lenia state array with shape `(*spatial_dims, channel_size)`.
        R: Kernel radius in grid units.

    Returns:
        The state rolled by whole cells, with all channels shifted together.

    """
    metrics = metrics_fn(state, R=R)
    center_of_mass_grid = metrics["center_of_mass_grid"]
    spatial_dims = state.shape[:-1]
    # Truncating the shift toward zero biases opposite sides of the midpoint
    # differently. Round the center to the nearest cell before translating it.
    nearest = jnp.floor(center_of_mass_grid + 0.5).astype(int)
    shifts = jnp.array(spatial_dims) // 2 - nearest
    return jnp.roll(state, shifts, axis=tuple(range(len(spatial_dims))))
