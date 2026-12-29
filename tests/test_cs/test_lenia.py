"""Tests for Lenia."""

import jax
import jax.numpy as jnp
import pytest

from cax.cs.lenia import Lenia, LeniaRuleParams
from cax.cs.lenia.growth import LeniaGrowthParams
from cax.cs.lenia.kernel import LeniaKernelParams


def test_lenia_jit_init() -> None:
    """Test that Lenia can be instantiated under jax.jit."""

    @jax.jit
    def init_lenia() -> Lenia:
        kernel_params = LeniaKernelParams(r=jnp.array([1.0]), beta=jnp.array([[1.0]]))
        growth_params = LeniaGrowthParams(mean=jnp.array([0.5]), std=jnp.array([0.1]))
        rule_params = LeniaRuleParams(
            channel_source=jnp.array([0]),
            channel_target=jnp.array([0]),
            weight=jnp.array([1.0]),
            kernel_params=kernel_params,
            growth_params=growth_params,
        )
        lenia = Lenia(
            spatial_dims=(32, 32),
            channel_size=1,
            R=5,
            T=10,
            rule_params=rule_params,
        )
        return lenia

    try:
        init_lenia()
    except Exception as e:
        pytest.fail(f"Lenia instantiation failed under jit: {e}")


def test_load_pattern_all_shipped_names() -> None:
    """Test that every shipped pattern loads with consistent shapes."""
    from cax.cs.lenia import PATTERN_NAMES, load_pattern

    for name in PATTERN_NAMES:
        pattern, rule_params = load_pattern(name)
        num_kernels = rule_params.weight.shape[0]
        assert pattern.ndim == 3
        assert rule_params.channel_source.shape == (num_kernels,)
        assert rule_params.channel_target.shape == (num_kernels,)
        assert rule_params.kernel_params.r.shape == (num_kernels,)
        assert rule_params.growth_params.mean.shape == (num_kernels,)


def test_load_pattern_unknown_name() -> None:
    """Test that an unknown pattern name is refused with the catalogue listed."""
    from cax.cs.lenia import load_pattern

    with pytest.raises(ValueError, match="Shipped patterns"):
        load_pattern("Gliderium")


def test_orbium_survives() -> None:
    """Orbium stays localized and travels at its catalogue speed after settling."""
    from cax.cs.lenia import load_pattern, metrics_fn

    pattern, rule_params = load_pattern("Orbium")
    R, T = 13, 10
    lenia = Lenia(
        spatial_dims=(64, 64), channel_size=1, R=R, T=T, rule_params=rule_params
    )
    state = jnp.zeros((64, 64, 1)).at[22:42, 22:42].set(pattern)
    _, states = lenia(state, num_steps=300, return_states=True)

    # Use step 100 as the starting point for 200 displacements on the torus.
    metrics = jax.vmap(lambda s: metrics_fn(s, R=R))(states[99:])
    delta = jnp.diff(metrics["center_of_mass_grid"], axis=0)
    size = jnp.array(state.shape[:2])
    delta = (delta + size / 2) % size - size / 2
    speed = jnp.linalg.norm(delta, axis=-1) * T / R

    assert float(metrics["mass"][1:].mean()) == pytest.approx(0.421, abs=0.002)
    assert float(speed.mean()) == pytest.approx(0.473, abs=0.003)
    assert metrics["concentration"].min() > 0.5


def test_pattern_kernel_defaults_and_override() -> None:
    """Gyrorbium uses bump4 unless overridden. Untagged patterns stay Gaussian."""
    from cax.cs.lenia import exponential_kernel_fn, gaussian_kernel_fn, load_pattern

    _, rule = load_pattern("Gyrorbium")
    system = Lenia(spatial_dims=(32, 32), channel_size=1, R=13, T=10, rule_params=rule)
    assert system.perceive.kernel_fn is exponential_kernel_fn

    override = Lenia(
        spatial_dims=(32, 32),
        channel_size=1,
        R=13,
        T=10,
        rule_params=rule,
        kernel_fn=gaussian_kernel_fn,
    )
    assert override.perceive.kernel_fn is gaussian_kernel_fn

    _, untagged = load_pattern("5N7KKM")
    multi = Lenia(
        spatial_dims=(32, 32), channel_size=3, R=12, T=1, rule_params=untagged
    )
    assert multi.perceive.kernel_fn is gaussian_kernel_fn


def test_lenia_runs_in_3d() -> None:
    """Test that Lenia constructs, steps, and measures in three spatial dimensions."""
    from cax.cs.lenia import load_pattern, metrics_fn

    _, rule_params = load_pattern("Orbium")
    lenia = Lenia(
        spatial_dims=(16, 16, 16), channel_size=1, R=5, T=10, rule_params=rule_params
    )

    key = jax.random.key(0)
    state = jax.random.uniform(key, (16, 16, 16, 1))
    state_final, states = lenia(state, num_steps=4, return_states=True)

    assert state_final.shape == (16, 16, 16, 1)
    assert states.shape == (4, 16, 16, 16, 1)
    metrics = metrics_fn(state_final, R=5)
    assert metrics["center_of_mass"].shape == (3,)


def test_lenia_weights_normalize_per_target_channel() -> None:
    """Test that Lenia normalizes kernel weights per target channel."""
    from cax.cs.lenia import load_pattern

    orbium, orbium_rule = load_pattern("Orbium")
    state_one = jnp.zeros((64, 64, 1)).at[22:42, 22:42].set(orbium)
    lenia_one = Lenia(
        spatial_dims=(64, 64),
        channel_size=1,
        R=13,
        T=10,
        rule_params=orbium_rule,
    )

    # Stack three independent copies of Orbium with different total weights per
    # target channel: each channel must evolve identically to the single-channel case.
    stacked_rule = LeniaRuleParams(
        kernel_core=orbium_rule.kernel_core,
        channel_source=jnp.arange(3, dtype=jnp.int32),
        channel_target=jnp.arange(3, dtype=jnp.int32),
        weight=jnp.array([1.0, 2.5, 10.0]),
        kernel_params=LeniaKernelParams(
            r=jnp.repeat(orbium_rule.kernel_params.r, 3),
            beta=jnp.repeat(orbium_rule.kernel_params.beta, 3, axis=0),
        ),
        growth_params=LeniaGrowthParams(
            mean=jnp.repeat(orbium_rule.growth_params.mean, 3),
            std=jnp.repeat(orbium_rule.growth_params.std, 3),
        ),
    )
    lenia_three = Lenia(
        spatial_dims=(64, 64),
        channel_size=3,
        R=13,
        T=10,
        rule_params=stacked_rule,
    )
    assert jnp.allclose(lenia_three.update.normalized_weight, jnp.ones(3))

    out_one = lenia_one(state_one, num_steps=16)
    out_three = lenia_three(jnp.repeat(state_one, 3, axis=-1), num_steps=16)
    for channel in range(3):
        assert jnp.allclose(out_three[..., channel : channel + 1], out_one, atol=1e-5)

    # Multiple kernels per target channel with unequal channel sums and zero weight.
    mixed_rule = LeniaRuleParams(
        channel_source=jnp.array([0, 1, 0, 1, 2]),
        channel_target=jnp.array([0, 0, 1, 1, 2]),
        weight=jnp.array([0.2, 0.8, 3.0, 9.0, 0.0]),
        kernel_params=LeniaKernelParams(
            r=jnp.ones((5,)),
            beta=jnp.ones((5, 1)),
        ),
        growth_params=LeniaGrowthParams(
            mean=jnp.full((5,), 0.15),
            std=jnp.full((5,), 0.05),
        ),
    )
    lenia_mixed = Lenia(
        spatial_dims=(16, 16),
        channel_size=3,
        R=5,
        T=10,
        rule_params=mixed_rule,
    )
    assert jnp.allclose(
        lenia_mixed.update.normalized_weight,
        jnp.array([0.2, 0.8, 0.25, 0.75, 0.0]),
    )


def test_lenia_5n7kkm_survives_at_catalog_time_scale() -> None:
    """Test that 5N7KKM survives at its catalogued T=1 with per-channel weights."""
    from cax.cs.lenia import load_pattern, metrics_fn

    pattern, rule_params = load_pattern("5N7KKM")
    pattern_scaled = pattern.repeat(2, axis=0).repeat(2, axis=1)
    height, width, _ = pattern_scaled.shape
    row_start = 64 - height // 2
    col_start = 64 - width // 2
    state = (
        jnp.zeros((128, 128, 3))
        .at[row_start : row_start + height, col_start : col_start + width]
        .set(pattern_scaled)
    )

    lenia = Lenia(
        spatial_dims=(128, 128),
        channel_size=3,
        R=12,
        T=1.0,
        state_scale=2.0,
        rule_params=rule_params,
    )
    final_state = lenia(state, num_steps=64)
    metrics = metrics_fn(final_state, R=12)
    assert jnp.isfinite(metrics["mass"])
    assert metrics["mass"] > 0.0
    assert metrics["concentration"] > 0.3


def test_lenia_odd_spatial_dims_kernel_is_symmetric() -> None:
    """Test that kernel coordinates are symmetric on odd grid sizes."""
    from cax.cs.lenia import load_pattern

    _, rule_params = load_pattern("Orbium")
    lenia = Lenia(
        spatial_dims=(31, 35),
        channel_size=1,
        R=10,
        T=10,
        rule_params=rule_params,
    )
    kernel = jnp.real(jnp.fft.ifftn(lenia.perceive.kernel_fft, axes=(0, 1)))[..., 0]
    assert jnp.allclose(kernel.sum(), 1.0, atol=1e-5)
    # Periodic reflection symmetry: k[i, j] == k[-i mod H, -j mod W].
    reflected = jnp.roll(jnp.flip(kernel, axis=(0, 1)), shift=(1, 1), axis=(0, 1))
    assert jnp.allclose(kernel, reflected, atol=1e-6)


def test_lenia_zero_sum_kernel_is_finite() -> None:
    """Test that an all-zero kernel produces a finite FFT without NaN."""
    rule_params = LeniaRuleParams(
        channel_source=jnp.array([0]),
        channel_target=jnp.array([0]),
        weight=jnp.array([0.0]),
        kernel_params=LeniaKernelParams(r=jnp.array([1.0]), beta=jnp.array([[0.0]])),
        growth_params=LeniaGrowthParams(mean=jnp.array([0.15]), std=jnp.array([0.02])),
    )
    lenia = Lenia(
        spatial_dims=(16, 16),
        channel_size=1,
        R=5,
        T=10,
        rule_params=rule_params,
    )
    assert jnp.isfinite(lenia.perceive.kernel_fft).all()
    assert jnp.isfinite(lenia.update.normalized_weight).all()


def test_metrics_fn_extinct_and_uniform_grids_are_finite() -> None:
    """Test that extinct and uniform grids avoid NaN values and gradients."""
    from cax.cs.lenia import metrics_fn

    extinct = jnp.zeros((16, 16, 1))
    extinct_metrics = metrics_fn(extinct, R=5)
    assert float(extinct_metrics["mass"]) == 0.0
    assert float(extinct_metrics["concentration"]) == 0.0
    assert jnp.isfinite(extinct_metrics["center_of_mass"]).all()

    grad_extinct = jax.grad(
        lambda state: (
            metrics_fn(state, R=5)["concentration"]
            + jnp.sum(metrics_fn(state, R=5)["center_of_mass"])
        )
    )(extinct)
    assert jnp.isfinite(grad_extinct).all()

    uniform = jnp.full((16, 16, 1), 0.25)
    uniform_metrics = metrics_fn(uniform, R=5)
    assert jnp.isclose(uniform_metrics["concentration"], 0.0, atol=1e-6)
    grad_uniform = jax.grad(
        lambda state: (
            metrics_fn(state, R=5)["concentration"]
            + jnp.sum(metrics_fn(state, R=5)["center_of_mass"])
        )
    )(uniform)
    assert jnp.isfinite(grad_uniform).all()
