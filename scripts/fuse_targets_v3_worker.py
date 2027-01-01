
import sys, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

todo_file, out_file, bs = sys.argv[1], sys.argv[2], int(sys.argv[3])
items = json.loads(open(todo_file, "r", encoding="utf-8").read())

model_id = "Qwen/Qwen2.5-3B-Instruct"
q_tok = AutoTokenizer.from_pretrained(model_id)
q_tok.padding_side = "left"
q_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": 0})
q_model.eval()

SYS_MSG = (
    "Synthesize the reference captions and clean OCR text into 1-2 natural alt-text sentences (typically 14 to 28 words). "
    "STRICT RULES: (1) Only state objects, colors, and text explicitly supported by the references or OCR. "
    "(2) Keep descriptions concise—do NOT pad, repeat yourself, or guess room names like 'bathroom' unless stated. "
    "(3) Only quote short useful brand/product/title words from OCR; ignore garbled fragments. "
    "(4) Do NOT add filler like 'clearly visible', 'easy to read', or word counts. Output ONLY the alt-text."
)

def build_prompt(x):
    refs_block = "\n".join(f"- {r}" for r in x["refs"])
    user_msg = f"Reference captions:\n{refs_block}\nVisible OCR text: {x['ocr_str']}\n\nConcise alt-text:"
    return q_tok.apply_chat_template(
        [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": user_msg}],
        tokenize=False, add_generation_prompt=True,
    )

with open(out_file, "w", encoding="utf-8") as fout:
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        prompts = [build_prompt(x) for x in batch]
        inp = q_tok(prompts, padding=True, return_tensors="pt").to("cuda:0")
        in_len = inp["input_ids"].shape[1]
        with torch.no_grad():
            out = q_model.generate(
                **inp, max_new_tokens=55, do_sample=False,
                repetition_penalty=1.05,
                eos_token_id=q_tok.eos_token_id, pad_token_id=q_tok.pad_token_id,
            )
        texts = q_tok.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for x, t in zip(batch, texts):
            fout.write(json.dumps({"image_id": x["image_id"], "raw_fused": t}, ensure_ascii=False) + "\n")
        fout.flush()
