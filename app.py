import gradio as gr
from mistralai.client import Mistral

MISTRAL_MODELS = ["mistral-tiny", "mistral-small", "mistral-medium"]

system_prompt = """
    Please summarize this medical text.
    The summarized text will be used by a doctor so it should be precise and only mention info form the original input.
    The output text should be less than the input text.
"""


def summarize_text(text_input, api_key, selected_model):
    """
    Summarize medical text using Mistral's chat completion API
    """
    if not api_key or api_key.strip() == "":
        return "Error: Please provide a valid Mistral API key."

    if not text_input or text_input.strip() == "":
        return "Error: Please enter some text to summarize."

    try:
        # Initialize Mistral client
        client = Mistral(api_key=api_key)

        chat_response = client.chat.complete(
            model=selected_model,
            messages=[
                {
                    "role": "user",
                    "content": f"{system_prompt}:{text_input}",
                }
            ],
        )

        summary = chat_response.choices[0].message.content

        return summary

    except Exception as e:
        return f"Error: {str(e)}"


# Create Gradio interface
with gr.Blocks(title="Medical Text Summarization") as app:
    gr.Markdown("# 🏥 Medical Text Summarization with Mistral AI")
    gr.Markdown("Summarize medical texts using Mistral's powerful language models")

    with gr.Row():
        with gr.Column(scale=1):
            # API Key Input
            api_key_input = gr.Textbox(
                label="Mistral API Key",
                type="password",
                placeholder="Enter your Mistral API key...",
                info="Get your API key from https://mistral.ai",
            )

            # Model Selection
            model_dropdown = gr.Dropdown(
                choices=MISTRAL_MODELS,
                value=MISTRAL_MODELS[0],
                label="Select Mistral Model",
            )

        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Medical Text to Summarize",
                placeholder="Paste medical text here...",
                lines=10,
            )

            submit_button = gr.Button("Summarize", variant="primary")

            text_output = gr.Markdown(label="Summarized Text")

    # Event handlers
    submit_button.click(
        fn=summarize_text,
        inputs=[text_input, api_key_input, model_dropdown],
        outputs=text_output,
    )


if __name__ == "__main__":
    app.launch()
