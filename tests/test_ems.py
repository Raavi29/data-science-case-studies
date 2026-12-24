import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ems import EmployeeStore  # noqa: E402


def test_starts_with_sample_employee():
    s = EmployeeStore()
    assert 101 in s.all()
    assert s.get(101)["name"] == "Satya"


def test_add_and_search():
    s = EmployeeStore()
    s.add(102, "Asha", 30, "IT", 60000)
    assert s.get(102) == {"name": "Asha", "age": 30, "department": "IT", "salary": 60000}


def test_duplicate_id_rejected():
    s = EmployeeStore()
    with pytest.raises(ValueError):
        s.add(101, "Clash", 40, "HR", 70000)


def test_search_missing_returns_none():
    s = EmployeeStore()
    assert s.get(999) is None
