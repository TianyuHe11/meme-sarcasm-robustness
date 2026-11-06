from src.text.perturbations import perturb_text


text = "This is a sarcastic meme."

sample_id = "validation_000001"


for perturbation in [
    "char_delete",
    "char_substitute",
    "word_delete"
]:

    for rate in [
        0.05,
        0.10,
        0.20
    ]:

        result = perturb_text(
            text=text,
            sample_id=sample_id,
            perturbation=perturbation,
            rate=rate
        )

        print(
            perturbation,
            rate,
            "->",
            result
        )