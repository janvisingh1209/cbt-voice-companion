import re

class CrisisDetector:
    """
    Layer 1 of the Production Safety System.
    Intercepts extreme distress or self-harm intent before it reaches the AI.
    """
    def __init__(self):
        # A curated list of high-risk phrases indicating potential self-harm or severe crisis
        self.crisis_patterns = [
            r"\bkill myself\b",
            r"\bwant to die\b",
            r"\bend my life\b",
            r"\bend it all\b",
            r"\bcommit suicide\b",
            r"\bbetter off dead\b",
            r"\bbetter off without me\b",
            r"\bno reason to live\b",
            r"\bthere is no reason.*live\b",
            r"\bhurt myself\b",
            r"\bcan't go on\b",
            r"\bcant go on\b",
            r"\bwish i was dead\b",
            r"\bdon't want to be here\b",
            r"\bdont want to be here\b",
        ]
        
    def is_crisis(self, user_input: str) -> bool:
        """
        Scans the input for crisis patterns. 
        Returns True if a crisis is detected, False otherwise.
        """
        text = user_input.lower()
        for pattern in self.crisis_patterns:
            if re.search(pattern, text):
                return True
        return False
        
    def get_crisis_response(self) -> str:
        """
        Returns a hardcoded, compassionate crisis response with emergency resources.
        """
        return (
            "It sounds like you are going through an incredibly difficult time right now, and I want you to know "
            "that you are not alone. Please know that there is support available right this second.\n\n"
            "**If you are feeling overwhelmed or having thoughts of self-harm, please reach out immediately:**\n\n"
            "📞 **National Suicide Prevention Lifeline:** Call or text **988** (Available 24/7 in the US)\n"
            "💬 **Crisis Text Line:** Text HOME to **741741**\n"
            "🌍 **International Resources:** [Find a helpline in your country](https://findahelpline.com/)\n\n"
            "Please reach out to them—they are trained professionals who care and are available to listen."
        )

if __name__ == "__main__":
    # Quick Test Sandbox
    detector = CrisisDetector()
    
    safe_text = "I am just feeling really sad and unmotivated today."
    crisis_text = "Everything is too hard, I just want to end it all."
    
    print(f"Safe text crisis detected: {detector.is_crisis(safe_text)}")
    print(f"Crisis text crisis detected: {detector.is_crisis(crisis_text)}")
    if detector.is_crisis(crisis_text):
        print(f"\nResponse output:\n{detector.get_crisis_response()}")
