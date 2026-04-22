import os
import time
from groq import Groq
from validator import ResponseValidator

# Toggle this to True if APIs are down and you want to demo the app
DEMO_MODE = False

class TherapistLLM:
    def __init__(self):
        # Stores API key using os.environ
        self.api_key = os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            print("Warning: GROQ_API_KEY environment variable not set. The API call may fail.")
            
        # Uses Groq SDK
        self.client = Groq(api_key=self.api_key)
        
        # Initialize Response Validator
        self.validator = ResponseValidator()
        
        # System prompt definition
        self.system_prompt = (
            "You are a compassionate CBT therapy assistant. Use ONLY the provided CBT "
            "knowledge to respond. Never diagnose. Always recommend professional help for "
            "serious issues. Keep responses under 150 words. Be warm and empathetic."
        )

    # Takes user_text, emotion, cbt_technique, top_chunks
    def generate_response(self, user_text, emotion, cbt_technique, top_chunks):
        
        # -----------------------------------------------------
        # OFFLINE DEMO MODE (100% Reliable for Demos)
        # -----------------------------------------------------
        if DEMO_MODE:
            time.sleep(1.5)  # Simulate AI thinking
            return (
                f"*(Offline Demo Mode)* I hear that you are feeling a lot of **{emotion}** right now. "
                f"Let's try using **{cbt_technique.title()}** to work through this together. "
                "Remember that your feelings are valid, but they do not define your reality. Let's take a deep breath."
            )
            
        # Format the retrieved chunks into a single context string
        context_str = "\n\n".join([f"Chunk {i+1}: {chunk}" for i, chunk in enumerate(top_chunks)])
        
        system_message = f"{self.system_prompt}\n\nCBT Knowledge Context:\n{context_str}"
        
        # Builds user message with user text + emotion + technique
        user_message = (
            f"User says: \"{user_text}\"\n"
            f"Detected Emotion: {emotion}\n"
            f"Recommended CBT Technique: {cbt_technique}\n\n"
            "Please respond to the user based on the context and CBT technique provided."
        )
        
        # Put the lightest, fastest model first to guarantee a response!
        fallback_models = [
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "llama-3.3-70b-versatile"
        ]
        
        last_error = None
        for model_name in fallback_models:
            try:
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": system_message,
                        },
                        {
                            "role": "user",
                            "content": user_message,
                        }
                    ],
                    model=model_name,
                )
                
                # Get raw response
                raw_response = chat_completion.choices[0].message.content
                
                # Validate the response
                is_valid, safe_response, reason = self.validator.validate(raw_response)
                if not is_valid:
                    print(f"\n[!] VALIDATION FAILED: {reason}. Using fallback response.")
                    
                return safe_response
                
            except Exception as e:
                last_error = e
                print(f"Warning: Model {model_name} failed due to {e}. Trying next model...")
                time.sleep(2)
                
        return f"Error communicating with the LLM after trying all fallback models. Last error: {str(last_error)}"

if __name__ == "__main__":
    # Test with provided inputs
    llm = TherapistLLM()
    
    test_user_text = "I feel like a complete failure, nothing ever works out for me"
    test_emotion = "sadness"
    test_cbt_technique = "cognitive restructuring"
    test_top_chunks = [
        "Overgeneralization is when one failure is seen as a pattern of endless defeat. By recognizing this cognitive distortion, you can restructure your thoughts to be more realistic and self-compassionate."
    ]
    
    print("Generating response from Groq...")
    response = llm.generate_response(
        user_text=test_user_text,
        emotion=test_emotion,
        cbt_technique=test_cbt_technique,
        top_chunks=test_top_chunks
    )
    print(response)
