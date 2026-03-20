# import requests

# def check_model_pricing(model_id: str):
#     print(f"\n🔍 Checking OpenRouter pricing for: {model_id}")
#     print("-" * 50)
    
#     url = "https://openrouter.ai/api/v1/models"
    
#     try:
#         response = requests.get(url, timeout=10)
#         response.raise_for_status()
        
#         models_data = response.json().get("data", [])
        
#         for model in models_data:
#             if model.get("id") == model_id:
#                 pricing = model.get("pricing", {})
#                 prompt_price = float(pricing.get("prompt", 0))
#                 completion_price = float(pricing.get("completion", 0))
                
#                 if prompt_price == 0 and completion_price == 0:
#                     print("✅ RESULT: This model is 100% FREE.")
#                 else:
#                     print("❌ RESULT: This is a PAID model.")
#                     # Multiply by 1M to show the standard "Cost per 1M tokens" format
#                     print(f"  -> Input (Prompt) Cost:     ${prompt_price * 1_000_000:.2f} per 1M tokens")
#                     print(f"  -> Output (Completion) Cost: ${completion_price * 1_000_000:.2f} per 1M tokens")
#                 return
                
#         print(f"❌ ERROR: Model '{model_id}' was not found.")
#         print("Tip: Check your spelling. For Claude, try 'anthropic/claude-3.5-sonnet'")
        
#     except requests.exceptions.RequestException as e:
#         print(f"❌ ERROR: Failed to connect to OpenRouter API: {e}")

# if __name__ == "__main__":
#     # Test the model you asked about (adjusted to a real ID)
#     check_model_pricing("anthropic/claude-3.5-sonnet")
    
#     # Test a model that is actually free on OpenRouter to see the difference
#     check_model_pricing("meta-llama/llama-3-8b-instruct:free")

import json
import requests
from dotenv import dotenv_values

def test_api_key():
    print("\n" + "="*50)
    print("🚀 OPENROUTER API KEY TEST")
    print("="*50)

    # 1. Grab the key from your agentx/.env file
    env_vars = dotenv_values("agentx/.env")
    
    # NOTE: Ensure your .env file has a variable named OPENROUTER_API_KEY
    api_key = env_vars.get("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        print("\n❌ ERROR: Could not find 'OPENROUTER_API_KEY' in agentx/.env")
        return

    masked_key = f"{api_key[:12]}...{api_key[-4:]}"
    print(f"[1] Found API Key: {masked_key}")

    # 2. Setup the request
    print("\n[2] Sending test prompt to Claude 3.5 Sonnet...")
    url = "https://openrouter.ai/api/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # Optional OpenRouter headers for rankings
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "AgentX Test"
    }

    # We are sending a tiny prompt to keep costs at essentially zero
    payload = {
        "model": "stepfun/step-3.5-flash:free",
        "messages": [
            {"role": "user", "content": "Respond with exactly one word: 'Operational'."}
        ]
    }

    # 3. Fire the request
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=15)
        
        # Check if OpenRouter rejected the key/payment
        if response.status_code == 401:
            print("\n❌ ERROR 401: Unauthorized. Your API key is invalid.")
            return
        elif response.status_code == 402:
            print("\n❌ ERROR 402: Payment Required. Your OpenRouter account needs credits to use paid models.")
            return
            
        response.raise_for_status()
        data = response.json()
        
        # Extract the AI's response
        ai_message = data["choices"][0]["message"]["content"]
        
        print("\n✅ SUCCESS! The API Key works.")
        print("-" * 50)
        print(f"🤖 Claude's Response: {ai_message}")
        print("-" * 50)
        
    except requests.exceptions.RequestException as e:
        print(f"\n❌ HTTP ERROR: {e}")
        if response is not None:
            print(f"Details: {response.text}")
    except KeyError:
        print("\n❌ ERROR: Received unexpected JSON format from OpenRouter.")
        print(response.json())

if __name__ == "__main__":
    test_api_key()