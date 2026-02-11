import os
from huggingface_hub import InferenceClient
import gradio as gr

# Get token from environment variable
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL_NAME = "Qwen/Qwen3-Coder-Next"

client = InferenceClient(token=HF_TOKEN)

def chat_with_model(message, history):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a helpful, friendly, and safe assistant for children. Always explain things simply, use kind language, and avoid topics that are inappropriate for kids."},
            *history,
            {"role": "user", "content": message},
        ],
        max_tokens=150,
        temperature=0.7,
    )

    return response.choices[0].message.content

demo = gr.ChatInterface(
    fn=chat_with_model,
    title="Simple LLM Chatbot dedicated for kids"
)

demo.launch()