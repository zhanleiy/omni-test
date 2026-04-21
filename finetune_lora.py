"""
Qwen2.5-Omni 语音转文字 LoRA/QLoRA 微调脚本
用法:
    # LoRA (bf16)
    python finetune_lora.py \
        --model_path Qwen/Qwen2.5-Omni-7B \
        --data_path train_data.jsonl \
        --output_dir ./output_lora

    # QLoRA (int4, 显存最低约 10GB)
    python finetune_lora.py \
        --model_path Qwen/Qwen2.5-Omni-7B \
        --data_path train_data.jsonl \
        --output_dir ./output_qlora \
        --qlora
"""

import argparse
import json
import os

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from transformers import get_cosine_schedule_with_warmup, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from qwen_omni_utils import process_mm_info


class AudioSFTDataset(Dataset):
    def __init__(self, data_path: str):
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, processor):
    texts, labels_text = [], []
    audios_list = []

    for sample in batch:
        messages = sample["messages"]
        user_messages = [m for m in messages if m["role"] != "assistant"]
        assistant_reply = next(m["content"] for m in messages if m["role"] == "assistant")

        text = processor.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True
        )
        texts.append(text)
        labels_text.append(assistant_reply)

        audios, _, _ = process_mm_info(user_messages, use_audio_in_video=False)
        audios_list.append(audios)

    flat_audios = [a[0] if a else None for a in audios_list]
    valid_audios = [a for a in flat_audios if a is not None] or None

    inputs = processor(
        text=texts,
        audio=valid_audios,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )

    label_ids = processor.tokenizer(
        labels_text, return_tensors="pt", padding=True
    ).input_ids
    prompt_len = inputs.input_ids.shape[1]
    label_pad = torch.full((label_ids.shape[0], prompt_len), -100, dtype=torch.long)
    inputs["labels"] = torch.cat([label_pad, label_ids], dim=1)
    inputs["input_ids"] = torch.cat([inputs["input_ids"], label_ids], dim=1)
    if "attention_mask" in inputs:
        label_mask = torch.ones(label_ids.shape, dtype=inputs["attention_mask"].dtype)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], label_mask], dim=1)

    return inputs


def build_lora_config() -> LoraConfig:
    # 只注入 thinker 的 attention/MLP，跳过音频编码器和 talker
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "thinker.model.layers.*.self_attn.q_proj",
            "thinker.model.layers.*.self_attn.k_proj",
            "thinker.model.layers.*.self_attn.v_proj",
            "thinker.model.layers.*.self_attn.o_proj",
            "thinker.model.layers.*.mlp.gate_proj",
            "thinker.model.layers.*.mlp.up_proj",
            "thinker.model.layers.*.mlp.down_proj",
        ],
    )


def train(args):
    print(f"Loading model from {args.model_path} ...")

    if args.qlora:
        # QLoRA: 4-bit 量化加载，显存约 10~12GB
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.model_path,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        # LoRA: bf16 加载，显存约 16~20GB
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    # 冻结音频编码器、talker、code2wav
    for name, param in model.named_parameters():
        if any(k in name for k in ("audio_encoder", "talker", "code2wav")):
            param.requires_grad = False

    lora_config = build_lora_config()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)

    dataset = AudioSFTDataset(args.data_path)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor),
    )

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    total_steps = len(dataloader) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for step, batch in enumerate(dataloader):
            batch = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            if (step + 1) % 10 == 0 or (step + 1) == len(dataloader):
                print(f"Epoch {epoch+1}/{args.epochs}  Step {step+1}/{len(dataloader)}  Loss: {loss.item():.4f}")

        print(f"Epoch {epoch+1} avg loss: {total_loss / len(dataloader):.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    # 只保存 LoRA adapter，体积极小（几十 MB）
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"LoRA adapter saved to {args.output_dir}")
    print("推理时用 PeftModel.from_pretrained(base_model, adapter_path) 加载")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--data_path", type=str, default="train_data.jsonl")
    parser.add_argument("--output_dir", type=str, default="./output_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--qlora", action="store_true", help="使用 QLoRA (4-bit 量化，显存更低)")
    args = parser.parse_args()
    train(args)
