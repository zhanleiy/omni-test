"""
Qwen2.5-Omni 语音转文字微调脚本
用法:
    python finetune.py \
        --model_path Qwen/Qwen2.5-Omni-7B \
        --data_path train_data.jsonl \
        --output_dir ./output \
        --epochs 3 \
        --batch_size 1 \
        --lr 1e-5
"""

import argparse
import json
import os

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from transformers import get_cosine_schedule_with_warmup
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
    texts, audios_list = [], []
    labels_text = []

    for sample in batch:
        messages = sample["messages"]
        # 分离 user 消息和 assistant 回复
        user_messages = [m for m in messages if m["role"] != "assistant"]
        assistant_reply = next(m["content"] for m in messages if m["role"] == "assistant")

        text = processor.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True
        )
        texts.append(text)
        labels_text.append(assistant_reply)

        audios, _, _ = process_mm_info(user_messages, use_audio_in_video=False)
        audios_list.append(audios)

    # 对齐 batch 中的音频列表（每条样本只有一段音频）
    flat_audios = [a[0] if a else None for a in audios_list]
    valid_audios = [a for a in flat_audios if a is not None] or None

    inputs = processor(
        text=texts,
        audio=valid_audios,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False,
    )

    # 构造 labels：对 prompt 部分 mask 为 -100，只计算 assistant 回复的 loss
    label_ids = processor.tokenizer(
        labels_text, return_tensors="pt", padding=True
    ).input_ids
    # 拼接 input_ids 和 label_ids，prompt 部分用 -100 填充
    prompt_len = inputs.input_ids.shape[1]
    label_pad = torch.full((label_ids.shape[0], prompt_len), -100, dtype=torch.long)
    inputs["labels"] = torch.cat([label_pad, label_ids], dim=1)
    # input_ids 也需要拼接 label token 以便模型做 next-token prediction
    inputs["input_ids"] = torch.cat([inputs["input_ids"], label_ids], dim=1)
    if "attention_mask" in inputs:
        label_mask = torch.ones(label_ids.shape, dtype=inputs["attention_mask"].dtype)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], label_mask], dim=1)

    return inputs


def train(args):
    print(f"Loading model from {args.model_path} ...")
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)

    # 只微调 thinker（语言模型主干），冻结音频编码器以节省显存
    for name, param in model.named_parameters():
        if "audio_encoder" in name or "talker" in name or "code2wav" in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,}")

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

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} avg loss: {avg_loss:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--data_path", type=str, default="train_data.jsonl")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    train(args)
