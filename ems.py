"""
Employee Management System (EMS)  -- Data Science assignment 1
==============================================================

A menu-driven console app that stores employees in a dictionary keyed by
employee id. It practises dictionaries, functions, input validation and a menu
loop.

The data operations are kept in a small class (EmployeeStore) with no
input()/print(), so they can be unit-tested. The menu loop at the bottom is the
only interactive part.
"""

from __future__ import annotations

from typing import Any


class EmployeeStore:
    def __init__(self) -> None:
        # Start with one sample employee so "View All" has something to show.
        self.employees: dict[int, dict[str, Any]] = {
            101: {"name": "Satya", "age": 27, "department": "HR", "salary": 50000},
        }

    def add(self, emp_id: int, name: str, age: int, department: str, salary: float) -> None:
        if emp_id in self.employees:
            raise ValueError(f"Employee ID {emp_id} already exists.")
        self.employees[emp_id] = {
            "name": name,
            "age": age,
            "department": department,
            "salary": salary,
        }

    def get(self, emp_id: int) -> dict[str, Any] | None:
        return self.employees.get(emp_id)

    def all(self) -> dict[int, dict[str, Any]]:
        return self.employees


# ----------------------------- menu (interactive) --------------------------- #
def _read_int(prompt: str) -> int:
    while True:
        try:
            return int(input(prompt))
        except ValueError:
            print("Please enter a whole number.")


def view_employees(store: EmployeeStore) -> None:  # pragma: no cover
    if not store.all():
        print("No employees available.")
        return
    print(f"\n{'ID':<6}{'Name':<15}{'Age':<6}{'Department':<14}{'Salary':<10}")
    print("-" * 51)
    for emp_id, e in store.all().items():
        print(f"{emp_id:<6}{e['name']:<15}{e['age']:<6}{e['department']:<14}{e['salary']:<10}")


def main() -> None:  # pragma: no cover
    store = EmployeeStore()
    menu = (
        "\n==== Employee Management System ====\n"
        "1. Add Employee\n"
        "2. View All Employees\n"
        "3. Search for Employee\n"
        "4. Exit\n"
        "Choose an option: "
    )
    while True:
        choice = input(menu).strip()
        if choice == "1":
            emp_id = _read_int("Employee ID: ")
            if store.get(emp_id) is not None:
                print("That ID already exists. Try again.")
                continue
            name = input("Name: ")
            age = _read_int("Age: ")
            department = input("Department: ")
            salary = _read_int("Salary: ")
            store.add(emp_id, name, age, department, salary)
            print("Employee added successfully.")
        elif choice == "2":
            view_employees(store)
        elif choice == "3":
            emp_id = _read_int("Employee ID to search: ")
            e = store.get(emp_id)
            if e is None:
                print("Employee not found.")
            else:
                print(f"Name: {e['name']}, Age: {e['age']}, "
                      f"Department: {e['department']}, Salary: {e['salary']}")
        elif choice == "4":
            print("Thank you for using EMS. Goodbye.")
            break
        else:
            print("Please choose 1-4.")


if __name__ == "__main__":
    main()
