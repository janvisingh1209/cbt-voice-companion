from transformers import pipeline

class EmotionDetector:
    def __init__(self):
        # 1. Uses the pre-trained model from HuggingFace transformers pipeline
        # Loading the emotion detection model
        print("Loading emotion detection model...")
        self.classifier = pipeline(
            "text-classification", 
            model="j-hartmann/emotion-english-distilroberta-base", 
            top_k=1
        )
        
        # 4. Creates this mapping dictionary
        self.emotion_to_cbt = {
            "sadness"  : "cognitive restructuring",
            "fear"     : "exposure techniques",
            "anger"    : "cognitive reframing",
            "disgust"  : "behavioral activation",
            "surprise" : "mindfulness",
            "joy"      : "positive reinforcement"
        }

    def analyze(self, text):
        """
        2. Takes a text string as input
        Analyzes the text and returns emotion details and CBT recommendation.
        """
        # 3. Returns the top detected emotion and its confidence score
        # The pipeline with top_k=1 returns a list of lists: [[{'label': 'sadness', 'score': 0.9}]]
        result = self.classifier(text)[0][0]
        emotion = result['label']
        score = result['score']
        
        # 5. Returns both the emotion and mapped CBT technique
        # Handle 'neutral' which is output by the model but not in our main mapping
        cbt_technique = self.emotion_to_cbt.get(emotion, "general mindfulness")
        
        return {
            "emotion": emotion,
            "score": score,
            "cbt_technique": cbt_technique
        }

if __name__ == "__main__":
    detector = EmotionDetector()
    
    # 6. Test it with these 3 sample inputs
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
