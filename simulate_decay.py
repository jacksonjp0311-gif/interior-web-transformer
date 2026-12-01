"""Direct contribution of an isolated packet write under exponential decay."""

from math import log


def main():
    decay = 0.9
    print(f"Isolated write contribution at lambda = {decay}")
    print("Fractions are relative to the contribution immediately after its write.")
    print("Later deposits are held fixed. One update is one application of the recurrence.")
    print("The Qwen graft applies five updates per chunk. The public toy applies one")
    print("per forward pass and uses a different default decay of 0.95.")
    print()
    print("Later updates   Norm fraction   Squared-norm fraction")
    for updates in (0, 1, 5, 7, 10, 15, 20):
        norm_fraction = decay ** updates
        print(f"{updates:13d}   {norm_fraction:13.2%}   {norm_fraction ** 2:21.2%}")

    half_life = log(0.5) / log(decay)
    print()
    print(f"Norm half-life          {half_life:.4f} updates")
    print(f"Squared-norm half-life  {half_life / 2:.4f} updates")


if __name__ == "__main__":
    main()
