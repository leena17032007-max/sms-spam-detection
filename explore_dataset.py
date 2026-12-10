import pandas as pd

data = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    names=["label", "message"],
    encoding="latin-1"
)

print("First Five Messages:")
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nMessage Counts:")
print(data["label"].value_counts())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDuplicate Messages:")
print(data.duplicated().sum())

data = data.drop_duplicates()

print("\nDataset After Removing Duplicates:")
print(data.shape)

data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

print("\nFinal Dataset:")
print(data.head())

print("\nFinal Message Counts:")
print(data["label"].value_counts())