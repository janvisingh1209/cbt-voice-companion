import os
import json
from groq import Groq


class EmotionDetector:
    """
    Detects the dominant emotion in user text and maps it to a CBT technique.

    Previously this loaded a local HuggingFace transformers pipeline
    (j-hartmann/emotion-english-distilroberta-base), which required
    downloading and holding a full torch-based model in memory.

    To reduce memory usage on deployment (Render free tier, etc.), this
    now uses Groq's hosted LLM API to classify emotion instead, avoiding
    a second local transformer model alongside sentence-transformers.
    """

    VALID_EMOTIONS = ["sadness", "fear", "anger", "disgust", "surprise", "joy", "neutral"]

    def __init__(self):
        self.api_key = os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            print("Warning: GROQ_API_KEY environment variable not set.")

        self.client = Groq(api_key=self.api_key)

        self.emotion_to_cbt = {
            "sadness": "cognitive restructuring",
            "fear": "exposure techniques",
            "anger": "cognitive reframing",
            "disgust": "behavioral activation",
            "surprise": "mindfulness",
            "joy": "positive reinforcement"
        }

        self.system_prompt = (
            "You are an emotion classifier. Given a short piece of text, "
            "identify the single dominant emotion expressed. "
            "Respond with ONLY a JSON object in this exact format, no other text:\n"
            '{"emotion": "<one of: sadness, fear, anger, disgust, surprise, joy, neutral>", '
            '"confidence": <a number between 0 and 1>}'
        )

    def analyze(self, text):
        """
        Takes a text string as input.
        Returns a dict with the detected emotion, confidence score, and
        recommended CBT technique.
        """
        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": text}
                ],
                model="llama-3.1-8b-instant",
                temperature=0.0,
                max_tokens=50,
            )

            raw_response = chat_completion.choices[0].message.content.strip()
            parsed = json.loads(raw_response)

            emotion = parsed.get("emotion", "neutral").lower().strip()
            score = float(parsed.get("confidence", 0.5))

            if emotion not in self.VALID_EMOTIONS:
                emotion = "neutral"

        except Exception as e:
            print(f"Warning: Emotion classification failed ({e}), defaulting to neutral.")
            emotion = "neutral"
            score = 0.0

        cbt_technique = self.emotion_to_cbt.get(emotion, "general mindfulness")

        return {
            "emotion": emotion,
            "score": score,
            "cbt_technique": cbt_technique
        }


if __name__ == "__main__":
    detector = EmotionDetector()

    sample_inputs = [
        "I always fail at everything",
        "Nobody likes me, I have no friends",
        "I feel so anxious and scared"
    ]

    print("\n--- Emotion Detection Tests ---")
    for text in sample_inputs:
        result = detector.analyze(text)
        print(f"\nInput: \"{text}\"")
        print(f"Detected Emotion: {result['emotion']} (confidence: {result['score']:.4f})")
        print(f"Recommended CBT Technique: {result['cbt_technique']}")