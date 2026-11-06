import pandas as pd

PREDICTIONS_PATH = "Team_Review/text/predictions_validation.csv"
VALIDATION_METADATA_PATH = "../566_text_model_meme/data/MMSoc_Memotion_exported/validation/metadata.csv"
OUTPUT_PATH = "Team_Review/text/manual_review.csv"

SEED = 42
SAMPLES_PER_GROUP = 8

notes = {
    "validation_000428": "Text is straightforward and does not contain an obvious sarcastic contrast.",
    "validation_000597": "OCR is noisy, but the text reads more like commentary than sarcasm.",
    "validation_000410": "Humorous statement, but not clearly sarcastic from the text alone.",
    "validation_000632": "Mostly descriptive text and titles; little direct sarcasm signal.",
    "validation_000394": "Motivational statement with no clear sarcastic wording.",
    "validation_000530": "Joke based on exaggeration, but still understandable as non-sarcastic humor.",
    "validation_000222": "Joke/reference text without a strong sarcastic contrast.",
    "validation_000322": "OCR-like text with little usable sarcasm signal; model correctly predicted class 0.",

    "validation_000512": "Positive statement may look like an ironic meme without image context, causing a false positive.",
    "validation_000016": "Exaggerated comparison may resemble sarcastic meme language, leading to a false positive.",
    "validation_000252": "Satirical wording about common sense and stupidity likely triggered a sarcasm prediction.",
    "validation_000446": "Generic statement with limited context; model may overinterpret meme-style phrasing as sarcasm.",
    "validation_000044": "The rhetorical joke format likely resembles sarcastic training examples.",
    "validation_000297": "Short ambiguous text provides little context and was incorrectly classified as sarcastic.",
    "validation_000448": "Contains an ironic political joke, which likely caused the model to predict sarcasm despite the label.",
    "validation_000431": "Absurd humorous contrast may have been interpreted as sarcasm.",

    "validation_000308": "Clear expectation-versus-outcome contrast provides a strong sarcasm signal.",
    "validation_000075": "Self-mocking rhetorical wording provides a strong sarcastic cue.",
    "validation_000034": "The reversal of the prank-call setup creates a clear sarcastic/comedic contrast.",
    "validation_000622": "Text contains an ironic identity/location joke that the model correctly detects.",
    "validation_000106": "Incongruous political joke provides a strong sarcasm signal.",
    "validation_000340": "Explicit ironic contrast between president and hell gives strong sarcasm cues.",
    "validation_000134": "Mocking question and punchline create a clear sarcastic tone.",
    "validation_000217": "Conversation format contains humorous irony that the model recognizes correctly.",

    "validation_000072": "Sarcasm is subtle and probability is near 0.5, making this a borderline false negative.",
    "validation_000202": "Text reads as sincere enthusiasm without image context, so sarcasm is difficult to detect.",
    "validation_000562": "OCR is highly noisy and fragmented, reducing usable sarcasm cues.",
    "validation_000136": "Mostly descriptive OCR text; sarcasm likely depends on image or external context.",
    "validation_000270": "The text appears as a direct instruction rather than sarcasm, making the label difficult from text alone.",
    "validation_000065": "OCR is fragmented and the sarcastic meaning is unclear from text alone.",
    "validation_000486": "The joke likely depends on the associated image comparison, so text-only classification misses it.",
    "validation_000667": "The humor depends strongly on the visual distracted-boyfriend reference, which the text model cannot see."
}

predictions_df = pd.read_csv(PREDICTIONS_PATH)
metadata_df = pd.read_csv(VALIDATION_METADATA_PATH)

review_df = predictions_df.merge(
    metadata_df[["sample_id", "text_input", "sarcasm_binary"]],
    on="sample_id",
    how="left"
)

correct_class_0 = review_df[
    (review_df["true_label"] == 0) &
    (review_df["predicted_label"] == 0)
].sample(n=SAMPLES_PER_GROUP, random_state=SEED)

incorrect_class_0 = review_df[
    (review_df["true_label"] == 0) &
    (review_df["predicted_label"] == 1)
].sample(n=SAMPLES_PER_GROUP, random_state=SEED)

correct_class_1 = review_df[
    (review_df["true_label"] == 1) &
    (review_df["predicted_label"] == 1)
].sample(n=SAMPLES_PER_GROUP, random_state=SEED)

incorrect_class_1 = review_df[
    (review_df["true_label"] == 1) &
    (review_df["predicted_label"] == 0)
].sample(n=SAMPLES_PER_GROUP, random_state=SEED)

manual_review_df = pd.concat(
    [
        correct_class_0,
        incorrect_class_0,
        correct_class_1,
        incorrect_class_1
    ],
    ignore_index=True
)

manual_review_df["review_category"] = (
    ["correct_class_0"] * 8 +
    ["incorrect_class_0"] * 8 +
    ["correct_class_1"] * 8 +
    ["incorrect_class_1"] * 8
)

manual_review_df["correct"] = (
    manual_review_df["true_label"] ==
    manual_review_df["predicted_label"]
)

manual_review_df["review_notes"] = (
    manual_review_df["sample_id"].map(notes)
)

manual_review_df = manual_review_df[
    [
        "sample_id",
        "text_input",
        "true_label",
        "predicted_label",
        "probability_1",
        "correct",
        "review_category",
        "review_notes"
    ]
]

manual_review_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("Saved:", OUTPUT_PATH)
print("Rows:", len(manual_review_df))
print("Missing notes:", manual_review_df["review_notes"].isna().sum())