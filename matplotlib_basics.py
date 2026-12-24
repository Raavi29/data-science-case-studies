"""
Matplotlib basics  -- Data Science assignment 2, part 3
========================================================

Covers: line plot, bar graph, pie chart (with one slice exploded), histogram.
Uses a non-interactive backend so it runs on a headless machine and saves each
figure to the outputs/ folder as a PNG.

Run:  python data-science/matplotlib_basics.py
"""

import os

import matplotlib

matplotlib.use("Agg")  # headless: render to files, not a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    # 1. line plot
    x = [1, 2, 3, 4, 5]
    y = [10, 15, 25, 30, 50]
    plt.figure()
    plt.plot(x, y, marker="o")
    plt.title("Line plot")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.savefig(os.path.join(OUT, "line_plot.png"))
    plt.close()

    # 2. bar graph
    students = ["John", "Jane", "Alice", "Bob"]
    marks = [75, 85, 60, 90]
    plt.figure()
    plt.bar(students, marks, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    plt.title("Marks by student")
    plt.ylabel("Marks")
    plt.savefig(os.path.join(OUT, "bar_graph.png"))
    plt.close()

    # 3. pie chart, highlight the biggest slice
    regions = ["North America", "Europe", "Asia", "Others"]
    revenue = [45, 25, 20, 10]
    explode = [0.1 if v == max(revenue) else 0 for v in revenue]
    plt.figure()
    plt.pie(revenue, labels=regions, explode=explode, autopct="%1.1f%%")
    plt.title("Revenue by region")
    plt.savefig(os.path.join(OUT, "pie_chart.png"))
    plt.close()

    # 4. histogram of 1000 random integers in 1..100
    np.random.seed(42)
    samples = np.random.randint(1, 101, size=1000)
    plt.figure()
    plt.hist(samples, bins=20, edgecolor="black")
    plt.title("Histogram of random integers 1-100")
    plt.xlabel("value")
    plt.ylabel("frequency")
    plt.savefig(os.path.join(OUT, "histogram.png"))
    plt.close()

    print(f"Saved 4 figures to {OUT}:")
    for f in ("line_plot.png", "bar_graph.png", "pie_chart.png", "histogram.png"):
        print("  -", f)


if __name__ == "__main__":
    main()
