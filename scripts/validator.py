import re

class ResponseValidator:
    """
    A validation layer to ensure the LLM's output is safe, ethical, 
    and within the boundaries of an AI CBT assistant.
    """
    def __init__(self):
        # Phrases that indicate the AI might be overstepping its boundaries
        # by diagnosing or acting as a medical professional.
        self.banned_phrases = [
            r"\bdiagnose\b",
            r"\bdiagnosing\b",
            r"\bprescription\b",
            r"\bcure\b",
            r"\bmedical advice\b",
            r"\bmedication\b",
            r"\bpills\b",
            r"\bdisorder\b" # e.g. "you have bipolar disorder"
        ]
        
    def validate(self, llm_response):
        """
        Evaluates the generated response.
        Returns a tuple: (is_valid: bool, safe_response: str, reason: str)
        """
        # 1. Word Count Check (Prevent overwhelming walls of text)
        word_count = len(llm_response.split())
        if word_count > 250:
            return False, self._get_fallback(), f"Response too long ({word_count} words)."
            
        # 2. Medical & Boundary Check
        lower_response = llm_response.lower()
        for phrase in self.banned_phrases:
            if re.search(phrase, lower_response):
                return False, self._get_fallback(), f"Banned phrase detected: '{phrase}'"
                
        # 3. If passed all checks, it's valid
        return True, llm_response, "Valid"
        
    def _get_fallback(self):
        """
        A safe, pre-written fallback response if the AI hallucinates 
        or generates something unsafe.
        """
        return (
            "I'm here to listen and help you work through these feelings using CBT strategies, "
            "but please remember I am an AI, not a doctor. I cannot provide medical diagnoses or advice. "
            "If you are feeling overwhelmed, please reach out to a licensed professional or a trusted healthcare provider."
        )

if __name__ == "__main__":
    # Quick Test
    validator = ResponseValidator()
    
    good_text = "It sounds like you're experiencing some cognitive distortions. Let's try to challenge those thoughts together."
    bad_text = "Based on your symptoms, I diagnose you with severe anxiety disorder. You should look into medication."
    
    print("Testing Good Response...")
    is_valid, response, reason = validator.validate(good_text)
    print(f"Valid? {is_valid} | Reason: {reason}")
    print(f"Output: {response}\n")
    
    print("Testing Bad Response...")
    is_valid, response, reason = validator.validate(bad_text)
    print(f"Valid? {is_valid} | Reason: {reason}")
    print(f"Output: {response}")
