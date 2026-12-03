import pytest
from tempfile import TemporaryDirectory

from helm.benchmark.scenarios.math_scenario import MATHScenario, is_equiv, is_equiv_chain_of_thought
from helm.benchmark.scenarios.scenario import Input, Output, Reference


@pytest.mark.skip(reason="competition_math has been disabled on Hugging Face Hub due to a DMCA takedown")
@pytest.mark.scenarios
def test_math_scenario_get_instances():
    math_scenario = MATHScenario(subject="number_theory", level="1")
    with TemporaryDirectory() as tmpdir:
        actual_instances = math_scenario.get_instances(tmpdir)
    assert len(actual_instances) == 77
    assert actual_instances[0].input == Input(text="What is the remainder when (99)(101) is divided by 9?")
    assert actual_instances[0].references == [Reference(output=Output(text="0"), tags=["correct"])]
    assert actual_instances[0].split == "train"


@pytest.mark.parametrize(
    "reference,prediction",
    [
        # Reference answers and model answers as they appear in MATH and HELM Lite outputs.
        (r"\text{odd}", "odd"),
        (r"\text{even}", r"\textbf{even}"),
        (r"\cfrac{25}{16}", r"\frac{25}{16}"),
        (r"\cfrac{25}{16}", r"\dfrac{25}{16}"),
        (r"8\frac47", r"8\,\frac{4}{7}"),
        (r"12\frac{3}{5}", r"12\;\frac{3}{5}"),
        (r"25,\!000", "25000"),
        ("500500", r"500,\!500"),
        ("6840", "6,840"),
        ("1540", "1,540"),
    ],
)
def test_is_equiv_formatting(reference: str, prediction: str):
    assert is_equiv(reference, prediction) == 1.0
    assert is_equiv_chain_of_thought(rf"So the answer is $\boxed{{{reference}}}$.", rf"$\boxed{{{prediction}}}$") == 1.0


@pytest.mark.parametrize(
    "reference,prediction",
    [
        (r"\text{odd}", "even"),
        ("25000", "2500"),
        ("1,540", "1,54"),
        ("1,540", "1540.5"),
        (r"\frac{25}{16}", r"\frac{16}{25}"),
        (r"144 \text{ m}^3", "145"),
    ],
)
def test_is_equiv_different_answers(reference: str, prediction: str):
    assert is_equiv(reference, prediction) == 0.0
