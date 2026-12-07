import pytest

from augurl.core import Budget
from augurl.core.budget import amount
from augurl.families.connectivity import training_recipe
from augurl.io import load_problem
from augurl.io.synthetic import write_synthetic_case


@pytest.mark.parametrize("account", ["selections", "money"])
@pytest.mark.parametrize("limit", [10**309, -(10**309)])
def test_budget_limit_too_large_for_float(account, limit):
    with pytest.raises(ValueError) as error:
        Budget({account: limit})
    assert str(error.value) == f"account {account!r} limit must be finite and nonnegative"
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__ is True


def test_charge_too_large_for_float():
    with pytest.raises(ValueError) as error:
        amount(10**400, "charge")
    assert str(error.value) == "charge must be finite and nonnegative"


def test_case_selection_budget_too_large_for_float(tmp_path):
    case = write_synthetic_case(tmp_path / "case", size=5, seed=42)
    with pytest.raises(ValueError) as error:
        load_problem(case, 10**309, training_recipe(6, 0.01, min_probability=0.001))
    assert str(error.value) == "account 'selections' limit must be finite and nonnegative"
