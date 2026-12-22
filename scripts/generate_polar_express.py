#!/usr/bin/env python3
"""CLI frontend for Polyglot's 200-digit Chebyshev-equioscillation Polar Express generator.

Delegates directly to `polyglot.optim.muon.compute_polar_express_schedule` (which runs C-accelerated
200-decimal-digit `decimal` arithmetic with double-root `(alpha - 1)^2` and `(beta - lt)^2` factors
cancelled analytically before rounding once to IEEE-754 `float64`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from polyglot.optim.muon import compute_polar_express_schedule


def format_python_constant(name: str, schedule: Sequence[tuple[float, float, float]]) -> str:
    lines = [f"{name}: tuple[tuple[float, float, float], ...] = ("]
    for a, b, c in schedule:
        lines.append(f"    ({a!r}, {b!r}, {c!r}),")
    lines.append(")")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, default=32, help="Number of Polar Express stages (default: 32)"
    )
    parser.add_argument(
        "--l0",
        type=str,
        default="1e-3",
        help="Initial singular-value lower bound l_0 (default: 1e-3)",
    )
    parser.add_argument(
        "--safety-factor",
        type=str,
        default="2e-2",
        help="Intermediate safety pullback epsilon (default: 2e-2)",
    )
    parser.add_argument(
        "--cushion",
        type=str,
        default="2e-2",
        help="Relative left-endpoint cushion l >= cushion * u (default: 2e-2)",
    )
    parser.add_argument(
        "--dps",
        type=int,
        default=200,
        help="Decimal digits of internal arbitrary-precision arithmetic (default: 200)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Print composite near-zero slope and FP64 singular-value convergence audit",
    )
    args = parser.parse_args()

    schedule = compute_polar_express_schedule(
        args.steps,
        l0=args.l0,
        safety_factor=args.safety_factor,
        cushion=args.cushion,
        prec=args.dps,
    )

    const_name = f"POLAR_EXPRESS_{args.steps}"
    print(format_python_constant(const_name, schedule))

    if args.verify:
        zero_slope = 1.0
        for a, _, _ in schedule:
            zero_slope *= a
        print(f"\n# Verification ({args.dps} decimal digits -> IEEE-754 float64):")
        print(f"#   Composite near-zero singular-value slope: {zero_slope:.6e}x")
        for test_sigma in (1e-8, 1e-6, 1e-4, 1e-2, 0.5, 1.0 / 1.01):
            x = float(test_sigma)
            for a, b, c in schedule:
                x = a * x + b * (x**3) + c * (x**5)
            print(
                f"#   FP64 response at sigma_0 = {test_sigma:9.2e} -> "
                f"{x:.16f} (|1 - x| = {abs(1.0 - x):.3e})"
            )


if __name__ == "__main__":
    main()
