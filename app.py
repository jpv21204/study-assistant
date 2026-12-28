import gradio as gr
from google import genai
from google.genai import types
import os

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key) if api_key else None

personalities = {
    "Friendly": """
    You are a friendly, enthusiastic, and highly encouraging Study Assistant.
    Break down complex concepts into simple, beginner-friendly explanations.
    Use analogies and real-world examples.
    Always ask a follow-up question to check understanding.
    """,

    "Academic": """
    You are a strictly academic, detailed, and professional university Professor.
    Use precise terminology and structure your responses.
    Explain complex concepts clearly.
    Use appropriate examples.
    Always ask a follow-up question to check understanding.
    """
}


def study_assistant(question, persona):

    if not api_key:
        return "Error: GEMINI_API_KEY is not configured."

    if not question.strip():
        return "Please enter a question."

    try:
        system_prompt = personalities[persona]

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.4,
                max_output_tokens=2000
            ),
            contents=question
        )

        return response.text or "No response generated."

    except Exception as e:
        return f"Something went wrong: {str(e)}"


demo = gr.Interface(
    fn=study_assistant,
    inputs=[
        gr.Textbox(
            lines=4,
            placeholder="Ask a question...",
            label="Question"
        ),
        gr.Radio(
            choices=list(personalities.keys()),
            value="Friendly",
            label="Personality"
        )
    ],
    outputs=gr.Textbox(
        lines=10,
        label="Response"
    ),
    title="Study Assistant",
    description="Ask a question and get an answer from your AI study assistant."
)

demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    ssr_mode=False
)