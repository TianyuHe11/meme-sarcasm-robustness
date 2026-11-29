import hashlib
import random
import string


NO_TEXT = "[NO_TEXT]"

PERTURBATION_SEED = 2026

CHAR_SUBSTITUTION_ALPHABET = (
    string.ascii_letters
    + string.digits
)


def _make_rng(
    sample_id,
    perturbation,
    rate,
    seed=PERTURBATION_SEED
):
    key = (
        f"{seed}|"
        f"{sample_id}|"
        f"{perturbation}|"
        f"{rate}"
    )

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).digest()

    derived_seed = int.from_bytes(
        digest[:8],
        byteorder="big"
    )

    return random.Random(
        derived_seed
    )


def _num_to_change(
    count,
    rate
):
    if rate < 0 or rate > 1:
        raise ValueError(
            "Rate must be between 0 and 1."
        )

    return min(
        count,
        round(count * rate)
    )


def character_deletion(
    text,
    rate,
    rng
):
    text = str(text)

    characters = list(text)

    eligible_indices = [
        index
        for index, character
        in enumerate(characters)
        if not character.isspace()
    ]

    number_to_delete = _num_to_change(
        len(eligible_indices),
        rate
    )

    if number_to_delete == 0:
        return text

    selected_indices = set(
        rng.sample(
            eligible_indices,
            number_to_delete
        )
    )

    result = "".join(
        character
        for index, character
        in enumerate(characters)
        if index not in selected_indices
    )

    if not result.strip():
        return NO_TEXT

    return result


def character_substitution(
    text,
    rate,
    rng
):
    text = str(text)

    characters = list(text)

    eligible_indices = [
        index
        for index, character
        in enumerate(characters)
        if not character.isspace()
    ]

    number_to_substitute = _num_to_change(
        len(eligible_indices),
        rate
    )

    if number_to_substitute == 0:
        return text

    selected_indices = rng.sample(
        eligible_indices,
        number_to_substitute
    )

    for index in selected_indices:

        original_character = (
            characters[index]
        )

        possible_replacements = [
            character
            for character
            in CHAR_SUBSTITUTION_ALPHABET
            if character != original_character
        ]

        characters[index] = rng.choice(
            possible_replacements
        )

    result = "".join(
        characters
    )

    if not result.strip():
        return NO_TEXT

    return result


def word_deletion(
    text,
    rate,
    rng
):
    text = str(text)

    words = text.split()

    number_to_delete = _num_to_change(
        len(words),
        rate
    )

    if number_to_delete == 0:
        return text

    selected_indices = set(
        rng.sample(
            range(len(words)),
            number_to_delete
        )
    )

    remaining_words = [
        word
        for index, word
        in enumerate(words)
        if index not in selected_indices
    ]

    result = " ".join(
        remaining_words
    )

    if not result.strip():
        return NO_TEXT

    return result


def perturb_text(
    text,
    sample_id,
    perturbation,
    rate,
    seed=PERTURBATION_SEED
):

    if perturbation not in [
        "char_delete",
        "char_substitute",
        "word_delete"
    ]:
        raise ValueError(
            f"Unknown perturbation: {perturbation}"
        )

    if rate < 0 or rate > 1:
        raise ValueError(
            "Rate must be between 0 and 1."
        )

    if text is None:
        text = NO_TEXT

    text = str(text)

    if not text.strip():
        text = NO_TEXT

    if text.strip() == NO_TEXT:
        return NO_TEXT

    rng = _make_rng(
        sample_id=sample_id,
        perturbation=perturbation,
        rate=rate,
        seed=seed
    )

    if perturbation == "char_delete":
        return character_deletion(
            text,
            rate,
            rng
        )

    if perturbation == "char_substitute":
        return character_substitution(
            text,
            rate,
            rng
        )

    if perturbation == "word_delete":
        return word_deletion(
            text,
            rate,
            rng
        )