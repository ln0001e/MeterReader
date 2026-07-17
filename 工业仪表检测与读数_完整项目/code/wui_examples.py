"""Simple approach: add example buttons manually"""
import gradio as gr
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

def on_example_click(example_idx):
    """Load the example image"""
    examples = ["imgs/263.jpg", "imgs/15.jpg", "imgs/288.jpg", 
                "imgs/392.jpg", "imgs/633.jpg", "imgs/729.jpg"]
    return examples[example_idx]

# Just add examples directly in the Interface - this should work
