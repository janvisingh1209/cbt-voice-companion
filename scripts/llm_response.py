
import os
import time
from dotenv import load_dotenv
from groq import Groq
from validator import ResponseValidator

load_dotenv()

# Toggle this to True if APIs are unavailable and you want to demo the app
DEMO_MODE = False


class TherapistLLM:

    def __init__(self):
        # Load Groq API key from the environment (Render) or a local .env file
        load_dotenv()
        self.api_key = os.environ.get("GROQ_API_KEY", "")

        if not self.api_key:
            print("Warning: GROQ_API_KEY environment variable not set.")

        self.client = Groq(api_key=self.api_key) if self.api_key else None

        # Initialize response validator
        self.validator = ResponseValidator()

        # System prompt
        self.system_prompt = (
            "You are a compassionate CBT therapy assistant having an ongoing conversation "
            "with the user.\n\n"

            "IMPORTANT CONVERSATION RULES:\n"
            "1. Treat the conversation history as important context. Do not treat every "
            "new message as a brand-new conversation.\n"
            "2. Acknowledge what the user has already told you and build on it.\n"
            "3. Do NOT repeatedly ask the same type of question, especially questions "
            "such as 'what are you thinking?', 'tell me more', or 'what was going "
            "through your mind?'.\n"
            "4. Do not restart a CBT exercise on every message. Continue the existing "
            "conversation naturally.\n"
            "5. If the user has already identified a thought, feeling, or situation, "
            "do not ask them to identify it again. Work with the information they gave you.\n"
            "6. Vary your responses naturally. Sometimes reflect, sometimes provide a "
            "CBT insight, sometimes suggest a small exercise, and sometimes ask one "
            "relevant follow-up question.\n"
            "7. Respond directly to what the user just said before giving advice.\n"
            "8. Never diagnose the user.\n"
            "9. Use ONLY the provided CBT knowledge when giving CBT guidance.\n"
            "10. Recommend professional help when the situation is serious or requires "
            "professional support.\n"
            "11. Keep responses under 150 words.\n"
            "12. Be warm, empathetic, conversational, and non-judgmental."
        )

    def generate_response(
        self,
        user_text,
        emotion,
        cbt_technique,
        top_chunks,
        conversation_history=None
    ):

        # -----------------------------------------------------
        # OFFLINE DEMO MODE
        # -----------------------------------------------------
        if DEMO_MODE:
            time.sleep(1.5)

            return (
                f"I hear that you're feeling a lot of **{emotion}** right now. "
                f"Let's try using **{cbt_technique.title()}** to work through "
                "this together. Your feelings are valid, and we can take this "
                "one step at a time."
            )

        if not self.client:
            return (
                "I’m not able to reach the AI service right now because the Groq key is missing. "
                "Please add GROQ_API_KEY in your Render environment variables and redeploy."
            )

        # -----------------------------------------------------
        # FORMAT RAG CONTEXT
        # -----------------------------------------------------
        context_str = "\n\n".join(
            [
                f"Chunk {i + 1}: {chunk}"
                for i, chunk in enumerate(top_chunks)
            ]
        )

        system_message = f"""
{self.system_prompt}

CBT Knowledge Context:
{context_str}

Important instructions:
- Base your CBT guidance on the retrieved knowledge.
- Do not invent CBT facts that are not supported by the context.
- Do not repeat the previous assistant response.
- Respond specifically to the user's latest message.
- If the user provides very little information, ask ONE relevant
  follow-up question instead of giving a long generic response.
"""

        # -----------------------------------------------------
        # CURRENT USER MESSAGE
        # -----------------------------------------------------
        user_message = (
            f'User says: "{user_text}"\n'
            f"Detected Emotion: {emotion}\n"
            f"Recommended CBT Technique: {cbt_technique}\n\n"
            "Respond naturally to the user's latest message."
        )

        # -----------------------------------------------------
        # BUILD CONVERSATION
        # -----------------------------------------------------

        messages = [
            {
                "role": "system",
                "content": system_message
            }
        ]

        # Add previous conversation as history, but avoid duplicating the current turn
        if conversation_history:
            history_messages = []
            last_history = conversation_history[-1]

            for message in conversation_history:
                role = message.get("role")
                content = message.get("content")

                if not role or not content:
                    continue

                # If the last history item exactly matches the current user text,
                # skip it here and add it later as the current user message.
                if (
                    message is last_history
                    and role == "user"
                    and content.strip() == user_text.strip()
                ):
                    continue

                if role in ["user", "assistant"]:
                    history_messages.append(
                        {
                            "role": role,
                            "content": content
                        }
                    )

            messages.extend(history_messages)

        # Add CURRENT user message as the latest turn
        messages.append(
            {
                "role": "user",
                "content": user_message
            }
        )

        # -----------------------------------------------------
        # FALLBACK MODELS
        # -----------------------------------------------------

        fallback_models = [
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "llama-3.3-70b-versatile"
        ]

        last_error = None

        # -----------------------------------------------------
        # TRY MODELS
        # -----------------------------------------------------

        for model_name in fallback_models:

            try:

                print(f"Trying Groq model: {model_name}")

                chat_completion = self.client.chat.completions.create(
                    messages=messages,
                    model=model_name,
                    temperature=0.5,
                    max_tokens=250
                )

                # Extract response
                raw_response = (
                    chat_completion
                    .choices[0]
                    .message
                    .content
                )

                # -------------------------------------------------
                # VALIDATE RESPONSE
                # -------------------------------------------------

                is_valid, safe_response, reason = (
                    self.validator.validate(raw_response)
                )

                if not is_valid:

                    print(
                        f"[!] VALIDATION FAILED: {reason}"
                    )

                    # Do NOT return an unsafe/invalid response
                    return (
                        "I want to make sure my response is helpful and safe. "
                        "Could you tell me a little more about what you're "
                        "experiencing right now?"
                    )

                print(
                    f"Successfully generated response using {model_name}"
                )

                return safe_response

            except Exception as e:

                last_error = e

                print(
                    f"Warning: Model {model_name} failed: {e}"
                )

                print("Trying next fallback model...")

                time.sleep(1)

        # -----------------------------------------------------
        # ALL MODELS FAILED
        # -----------------------------------------------------

        print("All Groq fallback models failed.")

        return (
            "I'm having trouble connecting to my response service right now. "
            "I'm still here with you, though. Take a slow breath and, if "
            "you're comfortable, tell me what you're feeling right now."
        )


# ---------------------------------------------------------
# LOCAL TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    llm = TherapistLLM()

    test_user_text = (
        "I feel like a complete failure, "
        "nothing ever works out for me"
    )

    test_emotion = "sadness"

    test_cbt_technique = "cognitive restructuring"

    test_top_chunks = [
        (
            "Overgeneralization is when one failure is seen as "
            "a pattern of endless defeat. By recognizing this "
            "cognitive distortion, you can restructure your "
            "thoughts to be more realistic and self-compassionate."
        )
    ]

    # Example previous conversation
    conversation_history = [
        {
            "role": "user",
            "content": "I am not feeling good."
        },
        {
            "role": "assistant",
            "content": (
                "I'm sorry you're having a difficult time. "
                "Would you like to tell me more about what "
                "is making you feel this way?"
            )
        }
    ]

    print("Generating response from Groq...")

    response = llm.generate_response(
        user_text=test_user_text,
        emotion=test_emotion,
        cbt_technique=test_cbt_technique,
        top_chunks=test_top_chunks,
        conversation_history=conversation_history
    )

    print("\nResponse:")
    print(response)

