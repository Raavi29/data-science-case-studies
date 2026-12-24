"""
NumPy basics  -- Data Science assignment 2, part 1
===================================================

Covers: 1D array stats, boolean indexing, 2D arrays & transpose, row/column
sums, element-wise ops, dot product, reshape & slicing.

Run:  python data-science/numpy_basics.py
"""

import numpy as np


def main() -> None:
    np.random.seed(42)  # reproducible "random" numbers

    # 1. 1D array 1..20
    a = np.arange(1, 21)
    print("1D array:", a)
    print("  sum   :", a.sum())
    print("  mean  :", a.mean())
    print("  median:", np.median(a))
    print("  std   :", round(a.std(), 4))
    print("  indices where element > 10:", np.where(a > 10)[0])

    # 2. 4x4 array 1..16
    b = np.arange(1, 17).reshape(4, 4)
    print("\n4x4 array:\n", b)
    print("transpose:\n", b.T)
    print("row-wise sums   :", b.sum(axis=1))
    print("column-wise sums:", b.sum(axis=0))

    # 3. two 3x3 random arrays, element-wise ops + dot product
    x = np.random.randint(1, 21, size=(3, 3))
    y = np.random.randint(1, 21, size=(3, 3))
    print("\nx:\n", x, "\ny:\n", y)
    print("x + y:\n", x + y)
    print("x - y:\n", x - y)
    print("x * y (element-wise):\n", x * y)
    print("x . y (dot/matrix product):\n", x.dot(y))

    # 4. reshape 1..12 into 3x4 and slice first two rows, last two columns
    c = np.arange(1, 13).reshape(3, 4)
    print("\n3x4 array:\n", c)
    print("first two rows, last two columns:\n", c[:2, -2:])


if __name__ == "__main__":
    main()
