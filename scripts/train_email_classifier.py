"""
DistilBERT Training, ONNX Export, and INT8 Quantization Script
Domain 3: Cybersecurity & Threat Intelligence - Multimodal Phishing Detection Engine

Member 2 Ownership:
1. Prepare Email Data: Loads public Phishing Email Dataset from HuggingFace (zefang-liu/phishing-email-dataset)
   - Labeled 0 for Safe Email
   - Labeled 1 for Phishing Email
2. Train the Text Classifier: Fine-tunes DistilBERT (or DeBERTa-v3-small) on email text.
3. Compress for Speed (ONNX INT8): Quantizes model into ONNX Runtime (INT8) for sub-30ms CPU inference.
"""

import os
import time
import argparse
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort

MODEL_NAME = "distilbert-base-uncased"
HF_DATASET_NAME = "zefang-liu/phishing-email-dataset"
OUTPUT_DIR = "models"
ONNX_FP32_PATH = os.path.join(OUTPUT_DIR, "email_classifier_fp32.onnx")
ONNX_INT8_PATH = os.path.join(OUTPUT_DIR, "email_classifier_int8.onnx")


class PhishingEmailDataset(Dataset):
    """PyTorch Dataset wrapper for tokenized phishing emails."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)


def load_and_prepare_hf_data(
    dataset_name: str = HF_DATASET_NAME,
    max_samples: int = 2000,
    test_size: float = 0.2
):
    """
    Downloads and maps the Hugging Face phishing dataset.
    Labels:
        'Safe Email'     -> 0
        'Phishing Email' -> 1
    """
    print(f"[*] Loading Hugging Face dataset: {dataset_name}...")
    dataset = load_dataset(dataset_name, split="train")

    # Filter out empty or null rows
    dataset = dataset.filter(lambda x: x["Email Text"] is not None and len(str(x["Email Text"]).strip()) > 10)

    # Balance and sample if specified for local CPU training speed
    if max_samples and max_samples < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(max_samples))

    texts = [str(t) for t in dataset["Email Text"]]
    # Map text labels to 0 and 1
    labels = [1 if str(l).strip() == "Phishing Email" else 0 for l in dataset["Email Type"]]

    split_idx = int(len(texts) * (1 - test_size))
    train_texts, val_texts = texts[:split_idx], texts[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]

    print(f"[+] Data loaded! Total samples: {len(texts)} (Train: {len(train_texts)}, Val: {len(val_texts)})")
    print(f"    Class balance: Phishing={sum(labels)}, Safe={len(labels) - sum(labels)}")

    return train_texts, val_texts, train_labels, val_labels


def train_distilbert(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    epochs: int = 1,
    batch_size: int = 16,
    lr: float = 3e-5
) -> Tuple[Any, Any]:
    """Fine-tunes DistilBERT on CPU / GPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on compute device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)

    print("[*] Tokenizing text data (max_length=128)...")
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)

    train_dataset = PhishingEmailDataset(train_encodings, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)

    model.train()
    for epoch in range(epochs):
        print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            if (step + 1) % 25 == 0 or (step + 1) == len(train_loader):
                print(f"    Step {step + 1}/{len(train_loader)} - Loss: {total_loss / (step + 1):.4f}")

    # Switch back to CPU for standard export
    model.to("cpu")
    return model, tokenizer


def export_to_onnx(model, tokenizer, output_path: str = ONNX_FP32_PATH) -> str:
    """Exports the trained model to ONNX with dynamic batch and sequence axes."""
    print(f"\n[*] Exporting model to ONNX: {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model.eval()

    dummy_text = "Security Alert: Verify your Microsoft 365 credentials in 24 hours."
    dummy_inputs = tokenizer(
        dummy_text,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_names = ["input_ids", "attention_mask"]
    output_names = ["logits"]
    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "sequence_length"},
        "attention_mask": {0: "batch_size", 1: "sequence_length"},
        "logits": {0: "batch_size"},
    }

    torch.onnx.export(
        model,
        (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
        output_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=14,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[+] Successfully exported FP32 ONNX model ({os.path.getsize(output_path) / (1024 * 1024):.2f} MB)")
    return output_path


def quantize_to_int8(input_path: str = ONNX_FP32_PATH, output_path: str = ONNX_INT8_PATH) -> str:
    """Applies dynamic INT8 quantization to achieve 4x size reduction and sub-30ms CPU latency."""
    print(f"[*] Quantizing {input_path} -> {output_path} (INT8 Dynamic)...")
    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
    )
    fp32_mb = os.path.getsize(input_path) / (1024 * 1024)
    int8_mb = os.path.getsize(output_path) / (1024 * 1024)
    compression_ratio = fp32_mb / int8_mb if int8_mb > 0 else 0
    print(f"[+] Quantization Complete! FP32: {fp32_mb:.2f} MB -> INT8: {int8_mb:.2f} MB (Compression: {compression_ratio:.1f}x)")
    return output_path


def benchmark_onnx_latency(onnx_path: str, tokenizer, iterations: int = 15) -> float:
    """Benchmarks CPU inference latency in milliseconds."""
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_options.intra_op_num_threads = 2
    session = ort.InferenceSession(onnx_path, sess_options, providers=["CPUExecutionProvider"])

    text = "Security Alert: Verify your Microsoft 365 credentials in 24 hours."
    encoded = tokenizer(text, max_length=128, padding="max_length", truncation=True, return_tensors="np")
    inputs = {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64)
    }

    # Warmup
    session.run(None, inputs)

    # Benchmark loop
    timings = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        session.run(None, inputs)
        timings.append((time.perf_counter() - t0) * 1000)

    avg_latency = float(np.mean(timings))
    print(f"[Benchmark] {os.path.basename(onnx_path)}: Average CPU latency = {avg_latency:.2f} ms")
    return avg_latency


def main():
    parser = argparse.ArgumentParser(description="DistilBERT Phishing Classifier: HF Dataset Training & INT8 Quantization")
    parser.add_argument("--samples", type=int, default=1500, help="Number of HuggingFace email samples to train on")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--skip-train", action="store_true", help="Skip fine-tuning and export base architecture directly")
    args = parser.parse_args()

    print("=================================================================")
    print(" Multimodal Phishing Engine - DistilBERT HF Training & ONNX INT8")
    print("=================================================================")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if not args.skip_train:
        # Step 1: Prepare data from HuggingFace
        train_texts, val_texts, train_labels, val_labels = load_and_prepare_hf_data(
            max_samples=args.samples
        )

        # Step 2: Fine-tune DistilBERT
        model, tokenizer = train_distilbert(
            train_texts=train_texts,
            train_labels=train_labels,
            val_texts=val_texts,
            val_labels=val_labels,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
    else:
        print("[*] Skipping training loop; initializing base DistilBERT architecture...")
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # Step 3: Export to ONNX FP32
    fp32_model_path = export_to_onnx(model, tokenizer)

    # Step 4: Quantize to ONNX INT8
    int8_model_path = quantize_to_int8(fp32_model_path)

    # Step 5: Benchmark CPU latency
    latency = benchmark_onnx_latency(int8_model_path, tokenizer)

    print("\n[✓] Pipeline finished successfully!")
    print(f"    INT8 Model: {int8_model_path}")
    print(f"    CPU Latency: {latency:.2f} ms (<30 ms target)")


if __name__ == "__main__":
    main()
