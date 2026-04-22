import os
from google import genai

print("Pinging Google Gemini servers...")
try:
    # Uses the GEMINI_API_KEY from your environment
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-1.5-flash",
        contents="Say 'Servers are online!'"
    )
    print("\n✅ SUCCESS! Google's servers are back online!")
    print("Response from Gemini:", response.text.strip())
    print("\nYou can now set DEMO_MODE = False in llm_response.py to use the real AI.")
except Exception as e:
    print("\n❌ Servers are still overloaded.")
    print("Error:", str(e))
