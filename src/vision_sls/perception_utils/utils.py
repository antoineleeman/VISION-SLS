from itertools import product

import torch


def dcn(x):
    return x.detach().cpu().numpy()


def monomial_exponents(n, degree):
    """The powers of each monomial of n variables from degree 1 to degree, by degree, then by the powers from the last variable to the first.

    Learned coefficients are stored in this order: x0, x1, x0^2, x0 x1, x1^2, ...
    """
    powers = [p for p in product(range(degree + 1), repeat=n) if 0 < sum(p) <= degree]
    return sorted(powers, key=lambda p: (sum(p), p[::-1]))


def evaluate_monomials(x, exponents):
    """Monomials [terms, batch] of the columns of x [batch, n]."""
    return torch.stack([torch.stack([x[:, i] ** power for i, power in enumerate(powers) if power]).prod(dim=0)
                        for powers in exponents])
