
import sys, json, gc, torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from peft import PeftModel

todo_file, out_file, feat_pt, adapter_dir, bs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
items = json.loads(open(todo_file, "r", encoding="utf-8").read())
feats = torch.load(feat_pt, weights_only=True)

model_id = "Salesforce/blip2-opt-2.7b"
processor = Blip2Processor.from_pretrained(model_id)
tokenizer = processor.tokenizer

full_model = Blip2ForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True)
IMAGE_TOKEN_ID = full_model.config.image_token_id
opt_model = full_model.language_model
del full_model.vision_model, full_model.qformer, full_model.language_projection, full_model.query_tokens, full_model
gc.collect()

opt_model = PeftModel.from_pretrained(opt_model.to("cuda:0"), adapter_dir)
opt_model.eval()
emb_layer = opt_model.get_input_embeddings()

def run_batch(batch):
    seqs = [[IMAGE_TOKEN_ID] * 32 + tokenizer.encode(x["prompt"], add_special_tokens=True) for x in batch]
    max_l = max(len(s) for s in seqs)
    B = len(seqs)
    in_ids = torch.full((B, max_l), tokenizer.pad_token_id, dtype=torch.long, device="cuda:0")
    attn = torch.zeros((B, max_l), dtype=torch.long, device="cuda:0")
    vf_batch = torch.stack([feats[x["image_id"]] for x in batch]).to("cuda:0", torch.float16)
    emb = torch.zeros((B, max_l, vf_batch.shape[-1]), dtype=torch.float16, device="cuda:0")
    for j, s in enumerate(seqs):
        L = len(s); pad = max_l - L
        in_ids[j, pad:] = torch.tensor(s, dtype=torch.long, device="cuda:0")
        attn[j, pad:] = 1
        row_emb = emb_layer(in_ids[j]).to(torch.float16)
        row_emb[pad:pad+32] = vf_batch[j]
        emb[j] = row_emb
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        out = opt_model.generate(
            inputs_embeds=emb, attention_mask=attn,
            num_beams=5, max_new_tokens=65, no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)

with open(out_file, "w", encoding="utf-8") as fout:
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        try:
            texts = run_batch(batch)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            texts = [run_batch([x])[0] for x in batch]
        for x, t in zip(batch, texts):
            fout.write(json.dumps({"image_id": x["image_id"], "pred": t.strip()}, ensure_ascii=False) + "\n")
        fout.flush()
