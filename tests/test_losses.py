import pytest
import torch

from nbvoice.losses import _abs2, spectral_loss


def _reference_spectral_loss(est, ref, resolutions=((64, 16), (160, 40), (256, 64)), p=0.3):
    """The original formulation with complex abs(): same value, NaN gradient for subnormal differences."""
    total = 0.0
    for n_fft, hop in resolutions:
        win = torch.hann_window(n_fft)
        e = torch.stft(est, n_fft, hop, window=win, return_complex=True)
        r = torch.stft(ref, n_fft, hop, window=win, return_complex=True)
        em, rm = e.abs().clamp_min(1e-8), r.abs().clamp_min(1e-8)
        ec, rc = e * em.pow(p - 1), r * rm.pow(p - 1)
        total = total + 30 * (ec - rc).abs().pow(2).mean() + 70 * (em.pow(p) - rm.pow(p)).pow(2).mean()
    return total / len(resolutions)


def test_value_matches_original_formulation():
    g = torch.Generator().manual_seed(0)
    est, ref = torch.randn(2, 4000, generator=g), torch.randn(2, 4000, generator=g)
    assert torch.allclose(spectral_loss(est, ref), _reference_spectral_loss(est, ref), rtol=1e-5)


@pytest.mark.parametrize("v", [0.0, 1e-40, 1e-44])  # 1e-40, 1e-44: subnormal float32
def test_abs2_gradient_is_finite_for_tiny_values(v):
    # complex abs() backward is z/|z|; for subnormal z, 1/|z| overflows float32 and
    # the gradient becomes NaN. That is what turned training into NaN after ~12 steps.
    z = torch.full((8,), complex(v, v), dtype=torch.complex64, requires_grad=True)
    _abs2(z).sum().backward()
    assert torch.isfinite(torch.view_as_real(z.grad)).all()


def test_gradient_is_finite_where_estimate_equals_target():
    g = torch.Generator().manual_seed(1)
    ref = torch.randn(2, 4000, generator=g)
    ref[:, 1000:2000] = 0.0  # silent stretch: zero bins on both sides
    est = ref.clone().requires_grad_(True)
    spectral_loss(est, ref).backward()
    assert torch.isfinite(est.grad).all()
