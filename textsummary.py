import torch
import gradio as gr
from transformers import pipeline

pipe = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    torch_dtype=torch.float16
)
# text='''lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident, sunt in culpa qui officia deserunt mollit anim id est laborum.'''


def summary(input):
    output=pipe(input)
    return output[0]['summary_text']

gr.close_all()

# demo=gr.Interface(fn=summary,inputs="text",outputs="text")
demo=gr.Interface(fn=summary,inputs=[gr.Textbox(lines=7, placeholder="Enter your text here...")],outputs=[gr.Textbox(label="Summary")],title="Text Summarization",description="This is a text summarization model that uses the distilbart-cnn-12-6 model from Hugging Face Transformers. Enter your text and click 'Submit' to get a summary.")
demo.launch()

