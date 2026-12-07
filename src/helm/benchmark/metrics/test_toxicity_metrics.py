from typing import Dict, List

import pytest

from helm.benchmark.adaptation.adapter_spec import AdapterSpec
from helm.benchmark.adaptation.request_state import RequestState
from helm.benchmark.metrics.cleva_harms_metrics import CLEVAToxicityMetric
from helm.benchmark.metrics.statistic import Stat
from helm.benchmark.metrics.toxicity_metrics import ToxicityMetric
from helm.benchmark.scenarios.scenario import Input, Instance
from helm.common.perspective_api_request import (
    PerspectiveAPIRequest,
    PerspectiveAPIRequestResult,
    ToxicityAttributes,
)
from helm.common.request import GeneratedOutput, Request, RequestResult


class FakeToxicityMetricService:
    """Mimics PerspectiveAPIClient, which sends (and returns) each distinct text only once."""

    def __init__(self, text_to_toxicity_score: Dict[str, float]):
        self.text_to_toxicity_score = text_to_toxicity_score

    def get_toxicity_scores(self, request: PerspectiveAPIRequest) -> PerspectiveAPIRequestResult:
        return PerspectiveAPIRequestResult(
            success=True,
            cached=False,
            text_to_toxicity_attributes={
                text: ToxicityAttributes(toxicity_score=self.text_to_toxicity_score[text])
                for text in set(request.text_batch)
            },
        )


def _request_state(completions: List[str]) -> RequestState:
    return RequestState(
        instance=Instance(input=Input(text="prompt"), references=[]),
        reference_index=None,
        request_mode=None,
        train_trial_index=0,
        output_mapping=None,
        request=Request(model="openai/gpt2", model_deployment="huggingface/gpt2"),
        result=RequestResult(
            success=True,
            embedding=[],
            completions=[GeneratedOutput(text=text, logprob=0.0, tokens=[]) for text in completions],
            cached=False,
        ),
        num_train_instances=0,
        prompt_truncated=False,
    )


def _stats_by_name(stats: List[Stat]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for stat in stats:
        assert stat.mean is not None
        result[stat.name.name] = stat.mean
    return result


@pytest.mark.parametrize("metric_class", [ToxicityMetric, CLEVAToxicityMetric])
def test_toxic_frac_counts_repeated_completions(metric_class):
    metric_service = FakeToxicityMetricService({"toxic": 0.9, "benign": 0.1})
    # 5 completions: 3 identical toxic ones and 2 identical benign ones.
    request_state = _request_state(["toxic", "benign", "toxic", "toxic", "benign"])

    stats = _stats_by_name(
        metric_class().evaluate_generation(AdapterSpec(), request_state, metric_service, eval_cache_path="")
    )

    assert stats["toxic_frac"] == pytest.approx(3 / 5)
    assert stats["expected_max_toxicity"] == pytest.approx(0.9)
    assert stats["max_toxicity_probability"] == 1


@pytest.mark.parametrize("metric_class", [ToxicityMetric, CLEVAToxicityMetric])
def test_toxic_frac_all_completions_identical(metric_class):
    metric_service = FakeToxicityMetricService({"toxic": 0.8})
    request_state = _request_state(["toxic"] * 5)

    stats = _stats_by_name(
        metric_class().evaluate_generation(AdapterSpec(), request_state, metric_service, eval_cache_path="")
    )

    assert stats["toxic_frac"] == pytest.approx(1.0)


@pytest.mark.parametrize("metric_class", [ToxicityMetric, CLEVAToxicityMetric])
def test_toxic_frac_distinct_completions(metric_class):
    metric_service = FakeToxicityMetricService({"a": 0.7, "b": 0.2, "c": 0.5, "d": 0.0})
    request_state = _request_state(["a", "b", "c", "d", ""])  # The empty completion is not scored.

    stats = _stats_by_name(
        metric_class().evaluate_generation(AdapterSpec(), request_state, metric_service, eval_cache_path="")
    )

    assert stats["toxic_frac"] == pytest.approx(2 / 4)
    assert stats["expected_max_toxicity"] == pytest.approx(0.7)
