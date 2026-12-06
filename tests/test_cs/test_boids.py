"""Tests for Boids."""

import jax
import pytest
from flax import nnx

from cax.cs.boids import Boids, BoidsPolicy


def test_boids_jit_init() -> None:
    """Test that Boids can be instantiated under jax.jit."""

    @jax.jit
    def init_boids() -> Boids:
        rngs = nnx.Rngs(0)
        policy = BoidsPolicy(rngs=rngs)
        boids = Boids(dt=0.01, velocity_half_life=0.1, boid_policy=policy)
        return boids

    try:
        init_boids()
    except Exception as e:
        pytest.fail(f"Boids instantiation failed under jit: {e}")


def test_boid_policy_isolated_boid_is_finite() -> None:
    """Test that a boid with no neighbor in range gives finite forces and gradients."""
    import jax.numpy as jnp
    from flax import nnx

    from cax.cs.boids import BoidsPolicy, BoidsState

    policy = BoidsPolicy(perception_radius=0.01, noise_scale=0.0, rngs=nnx.Rngs(0))

    # Two boids far apart on the torus: both are isolated.
    position = jnp.array([[0.1, 0.1], [0.6, 0.6]])
    velocity = jnp.zeros((2, 2))

    acceleration = policy(BoidsState(position=position, velocity=velocity), 0)
    assert jnp.isfinite(acceleration).all()

    # The policy is stateful (it draws rng noise), so for a raw jax transform it is
    # constructed inside the traced function: all of its state then lives at the
    # inner trace level.
    def loss(position: jax.Array) -> jax.Array:
        inner_policy = BoidsPolicy(
            perception_radius=0.01, noise_scale=0.0, rngs=nnx.Rngs(0)
        )
        return jnp.sum(
            inner_policy(BoidsState(position=position, velocity=velocity), 0)
        )

    grad = jax.grad(loss)(position)
    assert jnp.isfinite(grad).all()


def test_boid_policy_isolated_moving_boid_has_zero_acceleration() -> None:
    """Test that an isolated moving boid experiences no brake or chatter."""
    import jax.numpy as jnp

    from cax.cs.boids import BoidsState

    policy = BoidsPolicy(perception_radius=0.01, noise_scale=0.0, rngs=nnx.Rngs(0))

    position = jnp.array([[0.1, 0.1], [0.6, 0.6]])
    velocity = jnp.array([[0.3, -0.2], [-0.1, 0.4]])
    state = BoidsState(position=position, velocity=velocity)

    assert jnp.allclose(policy.alignment(state, 0), jnp.zeros(2))
    acceleration = policy(state, 0)
    assert jnp.allclose(acceleration, jnp.zeros(2))

    velocity_grad = jax.grad(
        lambda current_velocity: jnp.sum(
            BoidsPolicy(
                perception_radius=0.01, noise_scale=0.0, rngs=nnx.Rngs(0)
            ).alignment(BoidsState(position=position, velocity=current_velocity), 0)
        )
    )(velocity)
    assert jnp.isfinite(velocity_grad).all()
    assert jnp.allclose(velocity_grad, jnp.zeros_like(velocity))


def test_boid_policy_alignment_matches_neighbor_velocity() -> None:
    """Test that alignment steers toward the mean velocity of neighbors."""
    import jax.numpy as jnp

    from cax.cs.boids import BoidsState

    policy = BoidsPolicy(perception_radius=0.5, noise_scale=0.0, rngs=nnx.Rngs(0))

    position = jnp.array([[0.5, 0.5], [0.55, 0.5]])
    velocity = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    expected = jnp.array([-1.0, 1.0]) / jnp.sqrt(2.0)

    assert jnp.allclose(
        policy.alignment(BoidsState(position=position, velocity=velocity), 0),
        expected,
        atol=1e-6,
    )
