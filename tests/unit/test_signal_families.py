"""Signal ownership and the numeric contract shared by all producers."""

import subprocess
import sys
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from augurl.evaluate.base import Indicators, register_signal_family, validate_indicators
from augurl.objective import Objective, Term


def test_float32_indicator_retains_the_value_given():
    value = np.float32(1.25)
    result = Indicators({"sample": value}, {"sample": "1"}, 1, "test", 0)
    assert result.values["sample"] is value


negative_pc_values = [pytest.param(Decimal("-1e-500"), id="decimal")]
if sys.platform == "linux" and np.finfo(np.longdouble).maxexp > np.finfo(np.float64).maxexp:
    negative_pc_values.append(pytest.param(-np.finfo(np.longdouble).tiny, id="longdouble"))

    def test_extended_precision_indicator_outside_float64_range_is_refused():
        value = np.finfo(np.longdouble).max
        assert np.isfinite(value)
        assert float(value) == float("inf")
        with pytest.raises(ValueError, match="^indicator 'sample' must be finite$"):
            Indicators({"sample": value}, {"sample": "1"}, 1, "test", 0)


def test_connectivity_identity_uses_float32_square():
    ec = np.float32(1 + 2**-13)
    numerator = np.float32(1 + 2**-12)
    assert ec * ec == numerator
    result = Indicators({"PC": numerator, "EC": ec, "N": numerator}, {"PC": "1", "EC": "m^2", "N": "m^4"}, 1, "test", 0)
    assert result.values["EC"] is ec


@pytest.mark.parametrize("negative", negative_pc_values)
def test_negative_connectivity_rounding_to_zero_is_refused(negative):
    assert negative < 0
    assert float(negative) == 0
    with pytest.raises(ValueError, match="^indicator 'PC' must be finite and nonnegative$"):
        Indicators({"PC": negative, "EC": 0, "N": 0}, {"PC": "1", "EC": "m^2", "N": "m^4"}, 1, "test", 0)


def test_missing_indicators_include_family_and_producer_requirements():
    result = SimpleNamespace(values={"PC": 0}, units={"PC": "1"}, domain_area=1, route="test", seconds=0)
    with pytest.raises(ValueError, match="^missing indicators: EC, N, quality$"):
        validate_indicators(result, required=("PC", "quality"))


def test_negative_unowned_habitat_indicator_enters_weighted_sum():
    result = Indicators({"habitat:forest": -3, "other": 8}, {"habitat:forest": "ha", "other": "1"}, 1, "test", 0)
    objective = Objective(terms=(Term("habitat:forest", weight=2), Term("other", weight=0.5)))
    assert objective.evaluate(result, {}) == -2


def assert_refused_in_fresh_interpreter(tmp_path, program, message):
    result = subprocess.run([sys.executable, "-c", program], cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert result.stderr.rstrip().endswith(f"ValueError: {message}"), result.stderr


def test_importing_base_alone_enforces_connectivity_family(tmp_path):
    program = "from augurl.evaluate.base import Indicators\nIndicators({'PC': 1}, {'PC': '1'}, 1, 'test', 0)"
    assert_refused_in_fresh_interpreter(tmp_path, program, "missing indicators: EC, N")


def test_second_family_cannot_claim_pc():
    with pytest.raises(ValueError, match=r"\bPC\b"):
        register_signal_family(("PC",), lambda result: None)


def test_importing_an_external_producer_activates_its_family(tmp_path):
    (tmp_path / "example_family.py").write_text(
        "from augurl.evaluate.base import register_signal_family\n"
        "def check(result):\n"
        "    if result.values['quality'] > 1:\n"
        "        raise ValueError('quality exceeds one')\n"
        "register_signal_family(('quality',), check)\n",
        encoding="utf-8",
    )
    (tmp_path / "example_producer.py").write_text("import example_family\n", encoding="utf-8")
    program = (
        "import example_producer\n"
        "from augurl.evaluate.base import Indicators\n"
        "Indicators({'quality': 2}, {'quality': '1'}, 1, 'another producer', 0)"
    )
    assert_refused_in_fresh_interpreter(tmp_path, program, "quality exceeds one")
