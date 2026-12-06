"""Tests for Particle Life."""

import jax
import pytest

from cax.cs.particle_life import ParticleLife


def test_particle_life_jit_init() -> None:
    """Test that ParticleLife can be instantiated under jax.jit."""

    @jax.jit
    def init_particle_life() -> ParticleLife:
        num_classes = 3
        key = jax.random.key(0)
        attraction_matrix = jax.random.uniform(key, (num_classes, num_classes))
        particle_life = ParticleLife(
            num_classes=num_classes,
            dt=0.01,
            attraction_matrix=attraction_matrix,
        )
        return particle_life

    try:
        init_particle_life()
    except Exception as e:
        pytest.fail(f"ParticleLife instantiation failed under jit: {e}")


def test_particle_life_gradient_is_finite() -> None:
    """Test that perception gradients are finite despite the zero diagonal."""
    import jax.numpy as jnp

    from cax.cs.particle_life import ParticleLifePerceive, ParticleLifeState

    attraction_matrix = jnp.array([[1.0, -0.5], [0.5, 1.0]])
    perceive = ParticleLifePerceive(attraction_matrix=attraction_matrix)

    key = jax.random.key(0)
    position = jax.random.uniform(key, (16, 2))
    class_id = jnp.zeros((16,), dtype=jnp.int32).at[8:].set(1)
    velocity = jnp.zeros((16, 2))

    def loss(position: jax.Array) -> jax.Array:
        state = ParticleLifeState(
            class_id=class_id, position=position, velocity=velocity
        )
        return jnp.sum(perceive(state).acceleration)

    grad = jax.grad(loss)(position)
    assert jnp.isfinite(grad).all()


def test_particle_life_coincident_particles_are_finite() -> None:
    """Test that overlapping distinct particles avoid 0/0 NaN values and gradients."""
    import jax.numpy as jnp

    from cax.cs.particle_life import ParticleLifePerceive, ParticleLifeState

    attraction_matrix = jnp.array([[1.0]])
    perceive = ParticleLifePerceive(attraction_matrix=attraction_matrix)

    position = jnp.array([[0.25, 0.25], [0.25, 0.25], [0.5, 0.5]])
    class_id = jnp.zeros((3,), dtype=jnp.int32)
    velocity = jnp.zeros((3, 2))

    perception = perceive(
        ParticleLifeState(class_id=class_id, position=position, velocity=velocity)
    )
    assert jnp.isfinite(perception.acceleration).all()

    grad = jax.grad(
        lambda current_position: jnp.sum(
            perceive(
                ParticleLifeState(
                    class_id=class_id,
                    position=current_position,
                    velocity=velocity,
                )
            ).acceleration
        )
    )(position)
    assert jnp.isfinite(grad).all()
