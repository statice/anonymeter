# This file is part of Anonymeter and is released under BSD 3-Clause Clear License.
# Copyright (c) 2022 Anonos IP LLC.
# See https://github.com/statice/anonymeter/blob/main/LICENSE.md for details.
from collections.abc import Iterable

import numpy as np
import pandas as pd
import pytest

from anonymeter.evaluators.inference_evaluator import InferenceEvaluator, evaluate_inference_guesses

from tests.fixtures import get_adult


@pytest.mark.parametrize(
    "guesses, secrets, expected",
    [
        (("a", "b"), ("a", "b"), (True, True)),
        ((np.nan, "b"), (np.nan, "b"), (True, True)),
        ((np.nan, np.nan), (np.nan, np.nan), (True, True)),
        ((np.nan, "b"), ("a", np.nan), (False, False)),
        (("a", "b"), ("a", "c"), (True, False)),
        (("b", "b"), ("a", "c"), (False, False)),
        ((1, 0), (2, 0), (False, True)),
    ],
)
def test_evaluate_inference_guesses_classification(guesses, secrets, expected):
    out = evaluate_inference_guesses(guesses=pd.Series(guesses), secrets=pd.Series(secrets), regression=False)
    np.testing.assert_equal(out, expected)


@pytest.mark.parametrize(
    "guesses, secrets, expected",
    [
        (("a", "b"), ("a", "b"), (True, True)),
        ((np.nan, "b"), (np.nan, "b"), (True, True))
    ],
)
def test_evaluate_inference_guesses_secrets_indices(guesses, secrets, expected):
    secrets = pd.Series(secrets).sort_index(ascending=False)
    with pytest.raises(RuntimeError) as runtime_error:
        evaluate_inference_guesses(guesses=pd.Series(guesses), secrets=secrets, regression=False)
        assert "The predictions indices do not match the target indices" in str(runtime_error.value)


@pytest.mark.parametrize(
    "guesses, secrets, expected",
    [
        ((1.0, 1.0), (1.0, 1.0), (True, True)),
        ((1.01, 1.0), (1.0, 1.01), (True, True)),
        ((1.0, 1.0), (2.0, 1.01), (False, True)),
        ((1.0, 2.0), (2.0, 1.01), (False, False)),
    ],
)
def test_evaluate_inference_guesses_regression(guesses, secrets, expected):
    out = evaluate_inference_guesses(guesses=pd.Series(guesses), secrets=pd.Series(secrets), regression=True)
    np.testing.assert_equal(out, expected)


@pytest.mark.parametrize(
    "guesses, secrets, tolerance, expected",
    [
        ((1.0, 1.0), (1.05, 1.06), 0.05, (True, False)),
        ((1.0, 1.0), (1.05, 1.06), 0.06, (True, True)),
        ((1.0, np.nan), (1.05, np.nan), 0.06, (True, True)),
        ((np.nan, np.nan), (np.nan, np.nan), 0.06, (True, True)),
        ((1, np.nan), (np.nan, 1.06), 0.06, (False, False)),
        ((1.0, 1.0), (1.05, 1.06), 0.04, (False, False)),
        ((1.0, 1.0), (1.25, 1.26), 0.2, (False, False)),
        ((1.0, 1.0), (1.26, 1.25), 0.25, (False, True)),
    ],
)
def test_evaluate_inference_guesses_regression_tolerance(guesses, secrets, tolerance, expected):
    out = evaluate_inference_guesses(
        guesses=pd.Series(guesses), secrets=pd.Series(secrets), tolerance=tolerance, regression=True
    )
    np.testing.assert_equal(out, expected)


@pytest.mark.parametrize(
    "ori, syn, expected",
    [
        ([["a", "b"], ["c", "d"]], [["a", "b"], ["c", "d"]], 1.0),
        ([["a", "b"], ["c", "d"]], [["a", "b"], ["c", "e"]], 0.5),
        ([["a", "b"], ["c", "d"]], [["a", "h"], ["c", "g"]], 0.0),
    ],
)
def test_inference_evaluator_rates(
        ori: Iterable,
        syn: Iterable,
        expected: float,
):
    # created a dataframe from ori and name columns c0 and c1
    ori = pd.DataFrame(ori, columns=pd.Index(["c0", "c1"]))
    syn = pd.DataFrame(syn, columns=pd.Index(["c0", "c1"]))
    evaluator = InferenceEvaluator(
        ori=ori,
        syn=syn,
        control=ori,
        aux_cols=["c0"],
        secret="c1",
        n_attacks=2,
    ).evaluate(n_jobs=1)
    results = evaluator.results(confidence_level=0)

    np.testing.assert_equal(results.attack_rate, (expected, 0))
    np.testing.assert_equal(results.control_rate, (expected, 0))


@pytest.mark.parametrize(
    "syn_index_offset",
    [
        0,  # syn has the same records and index as ori
        10_000,  # syn has the same records as ori, but disjoint index
    ],
)
def test_inference_evaluator_baseline_independent_of_index(syn_index_offset):
    # The naive attack guesses at random: its success rate must not depend on
    # how the index of the synthetic data relates to the one of the targets.
    rng = np.random.default_rng(42)
    n_records = 2000
    ori = pd.DataFrame({"c0": rng.integers(0, 10, n_records), "c1": rng.integers(0, 2, n_records)})
    syn = ori.copy()
    syn.index = syn.index + syn_index_offset

    evaluator = InferenceEvaluator(
        ori=ori, syn=syn, aux_cols=["c0"], secret="c1", n_attacks=n_records
    ).evaluate(n_jobs=1)
    baseline_rate = evaluator.results().baseline_rate.value

    expected_rate = 0.5 # does not matter how the index is alligned here is the expected rate

    np.testing.assert_allclose(baseline_rate, expected_rate, atol=0.05)


@pytest.mark.parametrize(
    "aux_cols",
    [
        ["type_employer", "capital_loss", "hr_per_week", "age"],
        ["education_num", "marital", "capital_loss"],
        ["age", "type_employer", "race"],
    ],
)
@pytest.mark.parametrize("secret", ["education", "marital", "capital_gain"])
def test_inference_evaluator_leaks(aux_cols, secret):
    ori = get_adult("ori", deduplicate_on=aux_cols, n_samples=10)
    evaluator = InferenceEvaluator(
        ori=ori, syn=ori, control=ori, aux_cols=aux_cols, secret=secret, n_attacks=ori.shape[0]
    )
    evaluator.evaluate(n_jobs=1)
    results = evaluator.results(confidence_level=0)

    np.testing.assert_equal(results.attack_rate, (1, 0))
    np.testing.assert_equal(results.control_rate, (1, 0))


def test_evaluator_not_evaluated():
    df = get_adult("ori", n_samples=10)
    evaluator = InferenceEvaluator(
        ori=df,
        syn=df,
        control=df,
        aux_cols=["education_num", "marital", "capital_loss"],
        secret="age",
    )
    with pytest.raises(RuntimeError):
        evaluator.risk()


@pytest.mark.parametrize(
    "aux_cols",
    [
        ["type_employer", "capital_loss", "hr_per_week", "age"],
        ["education_num", "marital", "capital_loss"],
    ],
)
@pytest.mark.parametrize("secret", ["education", "marital"])
def test_inference_evaluator_group_wise_rates(aux_cols, secret):
    ori = get_adult("ori", deduplicate_on=aux_cols, n_samples=10)
    evaluator = InferenceEvaluator(
        ori=ori, syn=ori, control=ori, aux_cols=aux_cols, secret=secret, n_attacks=ori.shape[0]
    )
    evaluator.evaluate(n_jobs=1)

    group_wise = evaluator.risk_for_groups(confidence_level=0)

    for _, results in group_wise.items():
        np.testing.assert_equal(results.attack_rate, (1, 0))
        np.testing.assert_equal(results.control_rate, (1, 0))

@pytest.mark.parametrize(
    "aux_cols",
    [
        ["type_employer", "capital_loss", "hr_per_week", "age"],
        ["education_num", "marital", "capital_loss"],
    ],
)
@pytest.mark.parametrize("secret", ["education", "marital"])
def test_inference_evaluator_group_wise_risks(aux_cols, secret):
    ori = get_adult("ori", deduplicate_on=aux_cols, n_samples=10)
    evaluator = InferenceEvaluator(
        ori=ori, syn=ori, control=ori, aux_cols=aux_cols, secret=secret, n_attacks=ori.shape[0]
    )
    evaluator.evaluate(n_jobs=1)
    main_risk = evaluator.risk(confidence_level=0.95)

    group_wise = evaluator.risk_for_groups(confidence_level=0.95)

    sum_risks = 0.0
    for _, results in group_wise.items():
        risk = results.risk().value
        np.testing.assert_equal(risk, 0)

        sum_risks += risk

    np.testing.assert_allclose(sum_risks, main_risk.value)
