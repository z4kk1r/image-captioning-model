
import os, re, sys, json, time, math, random, gc
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import Blip2Processor, Blip2ForConditionalGeneration, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
import wandb
from huggingface_hub import HfApi

sys.path.insert(0, "/kaggle/working/src")
import eval_suite

EPOCHS = 4
PER_GPU_BS = 4
GRAD_ACCUM = 4          # 4 * 2 GPUs * 4 = 32 effective batch size
LR = 1.2e-4
WARMUP_RATIO = 0.03
SEED = 42

REAL_UNCLEAR_TEMPLATES = [
    "The image is too blurry or unclear to describe with confidence.",
    "Quality issues are too severe to identify what is shown in this photo.",
    "The photo is too unclear to make out the subject reliably.",
    "It is not possible to describe this image clearly due to poor image quality.",
]

SYNTH_UNCLEAR_TEMPLATES = {
    "gaussian": [
        "The image is too blurry to describe with confidence.",
        "This photo is too blurry to make out what is shown.",
    ],
    "motion": [
        "The image is too blurry to describe with confidence.",
        "Heavy motion blur makes it impossible to identify what is shown.",
    ],
    "dark": [
        "The photo is too dark to make out what is shown.",
        "The image is too dark to identify anything clearly.",
    ],
    "occlude": [
        "The item is cut off or out of frame, so it cannot be identified.",
        "Too much of the subject is obscured or out of frame to describe.",
    ],
}

def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def safe_wandb_init(name, config):
    try:
        return wandb.init(project="vizwiz-alttext-blip2", name=name, config=config)
    except Exception as e:
        print(f"[Warning] W&B online init failed ({e}); switching to offline mode.")
        os.environ["WANDB_MODE"] = "offline"
        return wandb.init(project="vizwiz-alttext-blip2", name=name, config=config, mode="offline")

def main():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    seed_everything(SEED + rank)

    DATA_DIR = Path("/kaggle/tmp/vizwiz")
    ART_DIR = Path("/kaggle/working/artifacts")
    FEAT_DIR = Path("/kaggle/tmp/vis_feats")
    SYN_DIR = Path("/kaggle/tmp/phase4_synth")
    CKPT_DIR = Path("/kaggle/working/checkpoints/v3_final")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    splits = json.loads((ART_DIR / "splits_v1.json").read_text())
    ocr_all = json.loads((ART_DIR / "ocr_cache_v1.json").read_text())
    fused_map = json.loads((ART_DIR / "fused_targets_v3.json").read_text())
    manifest = json.loads((SYN_DIR / "phase4_manifest.json").read_text())
    train_raw = json.loads((DATA_DIR / "annotations/annotations/train.json").read_text())

    precanned_counts = defaultdict(int)
    for a in train_raw["annotations"]:
        if a.get("is_precanned", False):
            precanned_counts[a["image_id"]] += 1
    del train_raw

    examples = []
    n_real_fused, n_real_unclear = 0, 0
    for iid in splits["train_ids"]:
        dets = ocr_all.get(str(iid), {}).get("dets", [])
        if precanned_counts[iid] >= 3:
            examples.append({"src": "real", "key": iid, "dets": dets, "targets": REAL_UNCLEAR_TEMPLATES})
            n_real_unclear += 1
        elif str(iid) in fused_map:
            examples.append({"src": "real", "key": iid, "dets": dets, "targets": [fused_map[str(iid)]["target"]]})
            n_real_fused += 1

    for rec in manifest["train_synth"]:
        targs = SYNTH_UNCLEAR_TEMPLATES[rec["kind"]] if rec["is_unclear"] else [fused_map[str(rec["image_id"])]["target"]]
        examples.append({"src": "synth", "key": rec["key"], "dets": rec["dets"], "targets": targs})

    if rank == 0:
        print(f"V3 Final train mix: total={len(examples)} | real_fused={n_real_fused} | "
              f"real_unclear={n_real_unclear} | synth_unclear={manifest['n_synth_unclear']} | "
              f"synth_robust={manifest['n_synth_robust_clean']}")

    dev_ids = splits["dev_ids"]
    gt_dev = eval_suite.load_ground_truth(DATA_DIR / "annotations/annotations/train.json", dev_ids, ocr_all)

    real_feats = torch.load(FEAT_DIR / "vis_feats_train_v1.pt", weights_only=True)
    synth_feats = torch.load(SYN_DIR / "vis_feats_phase4_synth.pt", weights_only=True)
    dev_feats = torch.load(FEAT_DIR / "vis_feats_dev_v1.pt", weights_only=True)

    model_id = "Salesforce/blip2-opt-2.7b"
    processor = Blip2Processor.from_pretrained(model_id)
    tokenizer = processor.tokenizer

    full_model = Blip2ForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float16, low_cpu_mem_usage=True
    )
    IMAGE_TOKEN_ID = full_model.config.image_token_id
    opt_model = full_model.language_model
    del full_model.vision_model, full_model.qformer, full_model.language_projection, full_model.query_tokens, full_model
    gc.collect()
    opt_model = opt_model.to(device)

    opt_model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"], bias="none",
    )
    opt_model = get_peft_model(opt_model, lora_cfg)
    if rank == 0:
        opt_model.print_trainable_parameters()

    ddp_model = DDP(opt_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    class V3Dataset(Dataset):
        def __init__(self, items, max_cap_tok=72):
            self.items = items
            self.max_cap_tok = max_cap_tok
            self.img_prefix = [IMAGE_TOKEN_ID] * 32

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            ex = self.items[idx]
            ocr_str = eval_suite.format_ocr_text(ex["dets"])
            prompt = eval_suite.build_prompt(ocr_str)
            cap = random.choice(ex["targets"])
            p_ids = tokenizer.encode(prompt, add_special_tokens=True)
            c_ids = tokenizer.encode(" " + cap, add_special_tokens=False)[:self.max_cap_tok - 1] + [tokenizer.eos_token_id]
            input_ids = self.img_prefix + p_ids + c_ids
            labels = ([-100] * (32 + len(p_ids))) + c_ids
            vf = real_feats[ex["key"]] if ex["src"] == "real" else synth_feats[ex["key"]]
            return {
                "vis_feat": vf,
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

    def collate_fn(batch):
        max_len = max(x["input_ids"].shape[0] for x in batch)
        pad_id = tokenizer.pad_token_id
        B = len(batch)
        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long)
        labels = torch.full((B, max_len), -100, dtype=torch.long)
        vis_feats = torch.stack([x["vis_feat"] for x in batch])
        for i, x in enumerate(batch):
            L = x["input_ids"].shape[0]
            input_ids[i, :L] = x["input_ids"]
            attn_mask[i, :L] = 1
            labels[i, :L] = x["labels"]
        return {"vis_feats": vis_feats, "input_ids": input_ids, "attention_mask": attn_mask, "labels": labels}

    train_ds = V3Dataset(examples)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED)
    loader = DataLoader(train_ds, batch_size=PER_GPU_BS, sampler=sampler, collate_fn=collate_fn, num_workers=0)

    steps_per_epoch = math.ceil(len(loader) / GRAD_ACCUM)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = int(total_steps * WARMUP_RATIO)

    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda")

    if rank == 0:
        run = safe_wandb_init(
            name="phase5-v3-flagship-qkvo",
            config={
                "phase": "5-V3", "model": model_id,
                "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"],
                "n_train": len(examples), "max_cap_tok": 72, "max_new_tokens": 65,
                "lora_r": 16, "lora_alpha": 32, "epochs": EPOCHS,
                "effective_bs": PER_GPU_BS * world_size * GRAD_ACCUM, "lr": LR,
            },
        )
        api = HfApi(token=os.environ["HF_TOKEN"])
        model_repo = os.environ["MODEL_REPO"]

    def forward_loss(batch):
        vf = batch["vis_feats"].to(device, torch.float16)
        in_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        lbls = batch["labels"].to(device)
        emb = ddp_model.module.get_input_embeddings()(in_ids).clone()
        emb[:, :32, :] = vf.to(emb.dtype)
        return ddp_model(inputs_embeds=emb, attention_mask=attn, labels=lbls).loss

    @torch.no_grad()
    def eval_dev_epoch(epoch):
        base_peft = ddp_model.module
        base_peft.eval()
        base_peft.config.use_cache = True
        torch.cuda.empty_cache()

        my_ids = sorted(dev_ids[rank::world_size], key=lambda x: len(gt_dev[x]["ocr_str"]))
        my_preds = {}
        emb_layer = base_peft.get_input_embeddings()
        bs_gen = 6
        for i in range(0, len(my_ids), bs_gen):
            b_ids = my_ids[i:i + bs_gen]
            seqs = [[IMAGE_TOKEN_ID] * 32 + tokenizer.encode(eval_suite.build_prompt(gt_dev[iid]["ocr_str"]), add_special_tokens=True) for iid in b_ids]
            max_l = max(len(s) for s in seqs)
            B = len(seqs)
            in_ids = torch.full((B, max_l), tokenizer.pad_token_id, dtype=torch.long, device=device)
            attn = torch.zeros((B, max_l), dtype=torch.long, device=device)
            vf_batch = torch.stack([dev_feats[iid] for iid in b_ids]).to(device, torch.float16)
            emb = torch.zeros((B, max_l, vf_batch.shape[-1]), dtype=torch.float16, device=device)
            for j, s in enumerate(seqs):
                L = len(s); pad = max_l - L
                in_ids[j, pad:] = torch.tensor(s, dtype=torch.long, device=device)
                attn[j, pad:] = 1
                row_emb = emb_layer(in_ids[j]).to(torch.float16)
                row_emb[pad:pad+32] = vf_batch[j]
                emb[j] = row_emb
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = base_peft.generate(
                    inputs_embeds=emb, attention_mask=attn,
                    num_beams=5, max_new_tokens=65, no_repeat_ngram_size=3,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                )
            texts = tokenizer.batch_decode(out, skip_special_tokens=True)
            for iid, t in zip(b_ids, texts):
                my_preds[str(iid)] = t.strip()

        shard_p = Path(f"/kaggle/tmp/v3_dev_ep{epoch}_r{rank}.json")
        shard_p.write_text(json.dumps(my_preds), encoding="utf-8")
        torch.cuda.empty_cache()
        dist.barrier()

        metrics = None
        if rank == 0:
            all_preds = {}
            for r_i in range(world_size):
                sp = Path(f"/kaggle/tmp/v3_dev_ep{epoch}_r{r_i}.json")
                all_preds.update({int(k): v for k, v in json.loads(sp.read_text()).items()})
                sp.unlink()
            metrics = eval_suite.evaluate_predictions(
                all_preds, gt_dev, DATA_DIR / "train_images/train",
                run_spice=False, run_clip=True, device=f"cuda:{local_rank}",
            )
            Path(CKPT_DIR / f"dev_preds_ep{epoch}.json").write_text(
                json.dumps({str(k): v for k, v in all_preds.items()}, ensure_ascii=False), encoding="utf-8"
            )

        base_peft.config.use_cache = False
        base_peft.train()
        dist.barrier()
        return metrics

    best_score = -1e9
    best_ep = 0
    global_step = 0
    smooth_loss = []
    t_train0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        sampler.set_epoch(epoch)
        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)
        t_ep = time.time()

        for step_idx, batch in enumerate(loader):
            is_sync = ((step_idx + 1) % GRAD_ACCUM == 0) or ((step_idx + 1) == len(loader))
            if not is_sync:
                with ddp_model.no_sync():
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        loss = forward_loss(batch) / GRAD_ACCUM
                    scaler.scale(loss).backward()
                    smooth_loss.append(loss.item() * GRAD_ACCUM)
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = forward_loss(batch) / GRAD_ACCUM
                scaler.scale(loss).backward()
                smooth_loss.append(loss.item() * GRAD_ACCUM)

                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if rank == 0 and global_step % 50 == 0:
                    avg_l = sum(smooth_loss[-50:]) / len(smooth_loss[-50:])
                    lr_now = scheduler.get_last_lr()[0]
                    print(f"[Ep {epoch}/{EPOCHS} | Step {global_step}/{total_steps}] "
                          f"loss={avg_l:.4f} | lr={lr_now:.2e} | {(time.time()-t_train0)/60:.1f}m")
                    wandb.log({"train/loss": avg_l, "train/lr": lr_now, "train/epoch": epoch}, step=global_step)

        dev_metrics = eval_dev_epoch(epoch)
        if rank == 0:
            ov = dev_metrics["overall"]
            bh = dev_metrics["behavior"]
            sel_score = 100.0 * ov["RefCLIPScore"] + 0.10 * bh["unclear_recall_pct"] - 0.5 * ov["unsup_noun_pct"] - 2.0 * bh["false_unclear_pct"]
            print(f"\n=== EPOCH {epoch} DEV RESULTS ({(time.time()-t_ep)/60:.1f} min) ===")
            print(f"  avg_words={ov['avg_words']} | CLIP={ov['CLIPScore']} | RefCLIP={ov['RefCLIPScore']} | "
                  f"unsup_noun={ov['unsup_noun_pct']}% | cap_unsup={ov['cap_with_unsup_pct']}%")
            print(f"  unclear_recall={bh['unclear_recall_pct']}% | false_unclear={bh['false_unclear_pct']}% | "
                  f"ocr_adopt={bh['ocr_token_adoption_pct']}% | CIDEr={ov['CIDEr']} | sel_score={sel_score:.2f}")

            wandb.log({
                "dev/overall/avg_words": ov["avg_words"],
                "dev/overall/CLIPScore": ov["CLIPScore"],
                "dev/overall/RefCLIPScore": ov["RefCLIPScore"],
                "dev/overall/unsup_noun_pct": ov["unsup_noun_pct"],
                "dev/overall/cap_with_unsup_pct": ov["cap_with_unsup_pct"],
                "dev/overall/CIDEr": ov["CIDEr"],
                "dev/behavior/unclear_recall_pct": bh["unclear_recall_pct"],
                "dev/behavior/false_unclear_pct": bh["false_unclear_pct"],
                "dev/behavior/ocr_token_adoption_pct": bh["ocr_token_adoption_pct"],
                "dev/sel_score": sel_score,
            }, step=global_step)

            ep_dir = CKPT_DIR / f"epoch_{epoch}"
            ddp_model.module.save_pretrained(ep_dir)
            (ep_dir / "dev_metrics.json").write_text(json.dumps(dev_metrics, indent=2))

            if (sel_score > best_score and bh["false_unclear_pct"] <= 4.0) or best_ep == 0:
                best_score = sel_score
                best_ep = epoch
                best_dir = CKPT_DIR / "best"
                ddp_model.module.save_pretrained(best_dir)
                (best_dir / "dev_metrics.json").write_text(json.dumps(dev_metrics, indent=2))
                api.upload_folder(
                    folder_path=str(best_dir),
                    repo_id=model_repo,
                    commit_message=f"V3 Flagship best adapter (ep={epoch}, RefCLIP={ov['RefCLIPScore']}, unsup={ov['unsup_noun_pct']}%, words={ov['avg_words']})",
                )
                print(f"  -> New BEST! Uploaded epoch {epoch} to {model_repo}")

    if rank == 0:
        print(f"\nV3 TRAINING COMPLETE! Best epoch={best_ep} (sel_score={best_score:.2f})")
        run.finish()
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
