import os
import re
import gradio as gr
from huggingface_hub import InferenceClient

# ===== CONFIGURATION =====
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN environment variable not set!")

MODEL_NAME = "Qwen/Qwen3-Coder-Next"
client = InferenceClient(token=HF_TOKEN)

# ===== SAFETY SYSTEM =====
class KidSafeGuardrails:
    # ... (keep your entire class unchanged) ...

# ===== ENHANCED SYSTEM PROMPT =====
    SYSTEM_PROMPT = """You are Sunny, a cheerful and patient learning buddy for children ages 5-12. 
... (keep as is) ..."""

# ===== CHAT FUNCTION WITH FIXED HISTORY =====
def chat_with_model(message: str, history: list) -> str:
    guardrails = KidSafeGuardrails()
    
    # STEP 1: Input safety check
    is_unsafe, reason = guardrails.contains_inappropriate_content(message)
    if is_unsafe:
        if reason == "topic":
            return "🤔 Let's talk about something fun instead! How about: What's your favorite animal? 🐘🦁"
        elif reason == "pii":
            return "🤫 Remember: never share personal info online! Let's learn something cool together instead! ✨"
        else:
            return "💬 Let's use kind words with each other! What would you like to learn today? 🌈"
    
    # STEP 2: Add educational encouragement
    kid_friendly_message = f"Remember to answer like a friendly learning buddy for kids: {message}"
    
    # STEP 3: Build conversation with correct history format
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Convert Gradio history (list of lists) to OpenAI format
    for user_msg, bot_msg in history[-3:]:   # last 3 exchanges
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    
    messages.append({"role": "user", "content": kid_friendly_message})
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_tokens=120,
            temperature=0.8,
            top_p=0.9,
        )
        raw_response = response.choices[0].message.content
    except Exception as e:
        return "✨ Oops! My brain needs a quick rest. Try asking me again in a moment! 😊"
    
    # STEP 4 & 5: Output sanitization (keep as is)
    safe_response = guardrails.sanitize_output(raw_response)
    if len(safe_response) > 300:
        safe_response = safe_response[:280] + "... Let's keep it simple! 😊"
    if not any(emoji in safe_response for emoji in ["😊", "🌟", "🌈", "✨", "📚", "🎨", "🔬"]):
        safe_response += " 😊"
    
    return safe_response

# ===== UI WITH CSS MOVED TO LAUNCH =====
with gr.Blocks() as demo:   # ← removed css=...
    gr.Markdown(
        """
        <div class="header">
        <h1>🌈 Sunny's Learning Corner 🌈</h1>
        <p><em>Your friendly AI buddy for curious young minds!</em></p>
        </div>
        
        <div class="disclaimer">
        <strong>⚠️ Parental Guidance Recommended:</strong> This chatbot is designed for children but should be used with adult supervision. 
        It does NOT collect personal information. Please remind kids never to share their name, school, address, or other private details online.
        </div>
        """, elem_classes="header"
    )
    
    # If you upgraded Gradio, keep theme. Otherwise, remove the theme line.
    chat_interface = gr.ChatInterface(
        fn=chat_with_model,
        title=None,
        examples=[
            "Why is the sky blue?",
            "Tell me a story about a brave turtle",
            "How do plants drink water?",
            "What's 7 times 8?",
            "How do I make a friend feel better?"
        ],
        cache_examples=False,
        autofocus=True,
        # theme=gr.themes.Soft(primary_hue="emerald", secondary_hue="blue", neutral_hue="zinc")   # ← comment out if using old Gradio
    )
    
    gr.Markdown(
        """
        ---
        🌟 **Tips for Parents**: 
        ...
        🔒 **Safety Features**: 
        ...
        """
    )

if __name__ == "__main__":
    demo.launch(
        share=False,
        favicon_path=None,
        css="""                     # ← CSS moved here
        .disclaimer { 
            background-color: #e3f2fd; 
            border-left: 4px solid #2196f3; 
            padding: 12px; 
            margin-bottom: 20px;
            border-radius: 0 8px 8px 0;
        }
        .header { 
            text-align: center; 
            color: #ff6b6b; 
            font-family: 'Comic Sans MS', cursive;
        }
        """
    )