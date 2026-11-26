import random

from src.text.perturbations import (
    perturb_text,
    NO_TEXT
)


PERTURBATIONS = [
    "char_delete",
    "char_substitute",
    "word_delete"
]


RATES = [
    0.05,
    0.10,
    0.20
]


def test_missing_text():

    missing_inputs = [
        None,
        "",
        " ",
        "\t\n",
        "[NO_TEXT]",
        " [NO_TEXT] "
    ]

    for text in missing_inputs:

        for perturbation in PERTURBATIONS:

            for rate in RATES:

                result = perturb_text(
                    text=text,
                    sample_id="validation_000001",
                    perturbation=perturbation,
                    rate=rate
                )

                assert result == NO_TEXT, (
                    f"Missing text was corrupted: "
                    f"{text!r}, {perturbation}, {rate}"
                )


def test_deterministic_perturbations():

    text = "This is a sarcastic meme."
    sample_id = "validation_000001"

    for perturbation in PERTURBATIONS:

        for rate in RATES:

            first = perturb_text(
                text=text,
                sample_id=sample_id,
                perturbation=perturbation,
                rate=rate
            )

            random.seed(12345)
            random.random()

            second = perturb_text(
                text=text,
                sample_id=sample_id,
                perturbation=perturbation,
                rate=rate
            )

            assert first == second, (
                f"Non-deterministic result: "
                f"{perturbation}, {rate}"
            )


def test_empty_result():

    for perturbation in [
        "char_delete",
        "word_delete"
    ]:

        result = perturb_text(
            text="A",
            sample_id="validation_000001",
            perturbation=perturbation,
            rate=1.0
        )

        assert result == NO_TEXT


if __name__ == "__main__":

    test_missing_text()
    print("PASS: Missing-text preservation")

    test_deterministic_perturbations()
    print("PASS: Deterministic perturbations")

    test_empty_result()
    print("PASS: Empty-result handling")

    print("All perturbation tests passed.")