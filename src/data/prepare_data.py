import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = Path("data/raw/spam_data.csv")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "<url>", text)   # replace links
    text = re.sub(r"\d+", "<num>", text)              # replace numbers
    text = re.sub(r"[^a-zA-Z0-9\s<>]", "", text)      # remove special chars
    return text.strip()

def main():
    print("🔄 Loading raw dataset...")
    try:
        df = pd.read_csv(RAW_DATA_PATH)
    except FileNotFoundError:
        print(f"❌ File not found: {RAW_DATA_PATH}")
        return
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return

    # Check required columns
    if not {"label", "message"}.issubset(df.columns):
        print("❌ CSV must contain 'label' and 'message' columns.")
        return

    # Normalize labels (ham=0, spam=1)
    df["label"] = df["label"].astype(str).str.lower().map({"ham": 0, "spam": 1})

    print("🧹 Cleaning text...")
    df["message"] = df["message"].apply(clean_text)

    # Drop rows with missing messages or labels
    df = df.dropna(subset=["message", "label"])

    print("✂️ Splitting into train/test...")
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["label"]
    )

    # Drop NA in splits (just in case)
    train_df = train_df.dropna(subset=["message", "label"])
    test_df = test_df.dropna(subset=["message", "label"])

    print("💾 Saving processed datasets...")
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print("✅ Done! Saved train/test splits to data/processed/")

if __name__ == "__main__":
    main()
