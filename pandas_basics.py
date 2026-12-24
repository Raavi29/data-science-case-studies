"""
Pandas basics  -- Data Science assignment 2, part 2
====================================================

Covers: building a DataFrame, head(), describe(), group filtering, adding a
column, boolean filtering, groupby averages, sorting, saving to CSV.

Run:  python data-science/pandas_basics.py
Writes: outputs/employees_sorted.csv
"""

import os

import pandas as pd


def build_df() -> pd.DataFrame:
    data = {
        "Name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
        "Age": [24, 27, 22, 32, 29],
        "Department": ["HR", "Finance", "IT", "Marketing", "HR"],
        "Salary": [45000, 54000, 50000, 62000, 47000],
    }
    return pd.DataFrame(data)


def main() -> None:
    df = build_df()

    print("First five rows:\n", df.head())
    print("\nSummary of Age and Salary:\n", df[["Age", "Salary"]].describe())

    hr_avg = df.loc[df["Department"] == "HR", "Salary"].mean()
    print(f"\nAverage HR salary: {hr_avg}")

    # 2. add a Bonus column (10% of salary)
    df["Bonus"] = df["Salary"] * 0.10
    print("\nWith Bonus column:\n", df)

    # 3. employees aged 25..30
    print("\nAged 25-30:\n", df[(df["Age"] >= 25) & (df["Age"] <= 30)])

    # 4. average salary per department
    print("\nAverage salary by department:\n",
          df.groupby("Department")["Salary"].mean())

    # 5. sort by salary ascending and save to CSV
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "employees_sorted.csv")
    df.sort_values("Salary").to_csv(csv_path, index=False)
    print(f"\nSorted DataFrame saved to {csv_path}")


if __name__ == "__main__":
    main()
