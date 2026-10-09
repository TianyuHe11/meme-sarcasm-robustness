import pandas as pd

train_path = "data/MMSoc_Memotion_exported/train/metadata.csv"
validation_path = "data/MMSoc_Memotion_exported/validation/metadata.csv"
test_path = "data/MMSoc_Memotion_exported/test/metadata.csv"


train_df = pd.read_csv(train_path)
validation_df = pd.read_csv(validation_path)
test_df = pd.read_csv(test_path)


print("Train shape:", train_df.shape)
print("Validation shape:", validation_df.shape)
print("Test shape:", test_df.shape)

print("\nTrain columns:")
print(train_df.columns.tolist())

print("\nFirst 5 training rows:")
print(train_df.head())

print("\n" + "=" * 60)
print("LABEL COUNTS")
print("=" * 60)

print("\nTrain:")
print(train_df["sarcasm_binary"].value_counts().sort_index())

print("\nValidation:")
print(validation_df["sarcasm_binary"].value_counts().sort_index())

print("\nTest:")
print(test_df["sarcasm_binary"].value_counts().sort_index())


print("\n" + "=" * 60)
print("CHECKING REQUIRED COLUMNS")
print("=" * 60)

required_columns = [
    "sample_id",
    "text_input",
    "sarcasm_binary"
]

for column in required_columns:
    if column in train_df.columns:
        print(f"{column}: FOUND")
    else:
        print(f"{column}: MISSING")


print("\n" + "=" * 60)
print("CHECKING DUPLICATE SAMPLE IDS")
print("=" * 60)

print(
    "Train duplicates:",
    train_df["sample_id"].duplicated().sum()
)

print(
    "Validation duplicates:",
    validation_df["sample_id"].duplicated().sum()
)

print(
    "Test duplicates:",
    test_df["sample_id"].duplicated().sum()
)


train_ids = set(train_df["sample_id"])
validation_ids = set(validation_df["sample_id"])
test_ids = set(test_df["sample_id"])

print(
    "Train/Validation overlap:",
    len(train_ids & validation_ids)
)

print(
    "Train/Test overlap:",
    len(train_ids & test_ids)
)

print(
    "Validation/Test overlap:",
    len(validation_ids & test_ids)
)


print("\n" + "=" * 60)
print("CHECKING TEXT")
print("=" * 60)

print(
    "Train missing text_input:",
    train_df["text_input"].isna().sum()
)

print(
    "Validation missing text_input:",
    validation_df["text_input"].isna().sum()
)

print(
    "Test missing text_input:",
    test_df["text_input"].isna().sum()
)


print(
    "\nTrain [NO_TEXT]:",
    (train_df["text_input"] == "[NO_TEXT]").sum()
)

print(
    "Validation [NO_TEXT]:",
    (validation_df["text_input"] == "[NO_TEXT]").sum()
)

print(
    "Test [NO_TEXT]:",
    (test_df["text_input"] == "[NO_TEXT]").sum()
)

print("\n" + "=" * 60)
print("CHECKING SARCASM BINARY MAPPING")
print("=" * 60)

sarcasm_mapping = {
    "not_sarcastic": 0,
    "general": 1,
    "twisted_meaning": 1,
    "very_twisted": 1
}


def check_mapping(df, split_name):
    expected = df["sarcasm"].map(sarcasm_mapping)

    mismatches = (
        expected != df["sarcasm_binary"]
    ).sum()

    print(
        f"{split_name} mapping mismatches:",
        mismatches
    )


check_mapping(train_df, "Train")
check_mapping(validation_df, "Validation")
check_mapping(test_df, "Test")

print("\n" + "=" * 60)
print("CHECKING SPLIT COLUMN")
print("=" * 60)

print(
    "Train split values:",
    train_df["split"].unique()
)

print(
    "Validation split values:",
    validation_df["split"].unique()
)

print(
    "Test split values:",
    test_df["split"].unique()
)