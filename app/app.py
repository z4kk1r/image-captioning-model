try:
    import spaces
    GPU_DECORATOR = spaces.GPU(duration=60)
except ImportError:
    def GPU_DECORATOR(fn):
        return fn

import torch
import gradio as gr
from PIL import Image, ImageOps
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from peft import PeftModel
from rapidocr import RapidOCR
from ocr_utils import extract_ocr_v3

MODEL_ID = "Salesforce/blip2-opt-2.7b"
ADAPTERS = {
    "V3 Flagship (Balanced + Clean OCR)": "B4BUK4/vizwiz-alttext-lora-v3-final",
    "Phase 4 (Concise, Lowest Hallucination)": "B4BUK4/vizwiz-alttext-lora-phase4",
    "Track A (Benchmark Short)": "B4BUK4/vizwiz-alttext-lora-trackA",
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.bfloat16

ocr_engine = RapidOCR(params={"Global.log_level": "error"})
processor = Blip2Processor.from_pretrained(MODEL_ID)
base_model = Blip2ForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=DTYPE, low_cpu_mem_usage=True
).to(DEVICE)
base_model.eval()

base_model.language_model = PeftModel.from_pretrained(
    base_model.language_model, ADAPTERS["V3 Flagship (Balanced + Clean OCR)"], adapter_name="v3_final"
)
base_model.language_model.load_adapter(ADAPTERS["Phase 4 (Concise, Lowest Hallucination)"], adapter_name="phase4")
base_model.language_model.load_adapter(ADAPTERS["Track A (Benchmark Short)"], adapter_name="trackA")

MODE_TO_KEY = {
    "V3 Flagship (Balanced + Clean OCR)": "v3_final",
    "Phase 4 (Concise, Lowest Hallucination)": "phase4",
    "Track A (Benchmark Short)": "trackA",
    "Zero-Shot BLIP-2 (Baseline)": "zeroshot",
}

@GPU_DECORATOR
@torch.no_grad()
def generate_alt_text(image: Image.Image, mode: str, num_beams: int):
    if image is None:
        return "", "Please upload an image."
    pil = ImageOps.exif_transpose(image).convert("RGB")
    ocr_str = extract_ocr_v3(ocr_engine, pil)
    tokenizer = processor.tokenizer

    adapter_key = MODE_TO_KEY[mode]
    if adapter_key == "zeroshot":
        with base_model.language_model.disable_adapter():
            inp = processor(images=pil, return_tensors="pt").to(DEVICE, DTYPE)
            out = base_model.generate(
                **inp, num_beams=int(num_beams), max_new_tokens=65, no_repeat_ngram_size=3,
                eos_token_id=base_model.generation_config.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            caption = tokenizer.decode(out[0], skip_special_tokens=True).strip()
        return ocr_str, caption

    base_model.language_model.set_adapter(adapter_key)
    prompt = f"Visible text: {ocr_str}. Alt-text:"
    px = processor(images=pil, return_tensors="pt")["pixel_values"].to(DEVICE, DTYPE)
    v_out = base_model.vision_model(pixel_values=px)[0]
    v_mask = torch.ones(v_out.size()[:-1], dtype=torch.long, device=DEVICE)
    q_tok = base_model.query_tokens.expand(1, -1, -1)
    q_out = base_model.qformer(query_embeds=q_tok, encoder_hidden_states=v_out, encoder_attention_mask=v_mask)[0]
    vis_feat = base_model.language_projection(q_out.to(base_model.language_projection.weight.dtype)).to(DTYPE)

    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    in_ids = torch.tensor([[base_model.config.image_token_id] * 32 + p_ids], dtype=torch.long, device=DEVICE)
    attn = torch.ones_like(in_ids)
    emb = base_model.language_model.get_input_embeddings()(in_ids).clone()
    emb[:, :32, :] = vis_feat
    out = base_model.language_model.generate(
        inputs_embeds=emb, attention_mask=attn,
        num_beams=int(num_beams), max_new_tokens=65, no_repeat_ngram_size=3,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    caption = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    return ocr_str, caption

EXAMPLES = [
    ["examples/example_cd_text.jpg", "V3 Flagship (Balanced + Clean OCR)", 5],
    ["examples/example_blurry_unclear.jpg", "V3 Flagship (Balanced + Clean OCR)", 5],
    ["examples/example_cookies_bilingual.jpg", "V3 Flagship (Balanced + Clean OCR)", 5],
    ["examples/example_ensure_bottle.jpg", "Phase 4 (Concise, Lowest Hallucination)", 5],
]

with gr.Blocks(title="VizWiz Alt-Text Captioner (BLIP-2 + LoRA + OCR)") as demo:
    gr.Markdown(
        "# VizWiz Alt-Text Captioner (BLIP-2 OPT-2.7B + LoRA + RapidOCR V3)\n"
        "Generates assistive alt-text for photos taken by blind and low-vision users, reads visible text via RapidOCR V3, "
        "and states honestly when an image is too blurry, dark, or out of frame.\n\n"
        "*Tip: Switch between **V3 Flagship**, **Phase 4**, and **Zero-Shot** on the example images below!*"
    )
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", label="Upload Image")
            mode_in = gr.Radio(choices=list(MODE_TO_KEY.keys()), value="V3 Flagship (Balanced + Clean OCR)", label="Model Mode")
            beams_in = gr.Slider(minimum=1, maximum=5, step=1, value=5, label="Beam Search Width")
            btn = gr.Button("Generate Alt-Text", variant="primary")
        with gr.Column():
            ocr_out = gr.Textbox(label="Detected Visible Text (RapidOCR V3)", interactive=False)
            cap_out = gr.Textbox(label="Generated Alt-Text", lines=3, interactive=False)

    gr.Examples(examples=EXAMPLES, inputs=[img_in, mode_in, beams_in], outputs=[ocr_out, cap_out], fn=generate_alt_text, cache_examples=False)
    btn.click(fn=generate_alt_text, inputs=[img_in, mode_in, beams_in], outputs=[ocr_out, cap_out])

if __name__ == "__main__":
    demo.launch()
