import joblib
from pathlib import Path

MODEL_PATH = Path("models/spam_model.joblib")

def predict_message(message: str):
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return "error"
    prediction = model.predict([message])[0]
    label = "spam" if prediction == 1 else "ham"
    return label

def main():
    print("📩 SPAM SENTRY — Message Prediction")
    while True:
        msg = input("\nEnter a message (or type 'exit' to quit): ")
        if msg.lower() == "exit":
            break
        result = predict_message(msg)
        print(f"👉 Prediction: {result.upper()}")

if __name__ == "__main__":
    main()
