import argparse
import os
from typing import Dict, Tuple

import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet50
from tqdm import tqdm
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer, get_scheduler

TEXT_PATH = "D:/MultimodalFakeNewsAI/data/multimodal_train.tsv"
IMAGE_DIR = "D:/MultimodalFakeNewsAI/data/images"
MODEL_DIR = "D:/MultimodalFakeNewsAI/model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="Train text and image fake-news models.")
    parser.add_argument("--text-sample-size", type=int, default=50000, help="Max text rows for training+validation.")
    parser.add_argument("--image-sample-size", type=int, default=40000, help="Max image rows for training+validation.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--epochs", type=int, default=4, help="Epoch count.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--max-length", type=int, default=128, help="Max text token length.")
    return parser.parse_args()


def stratified_split(df: pd.DataFrame, label_col: str, val_ratio: float, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_parts = []
    val_parts = []
    for _, group in df.groupby(label_col):
        group = group.sample(frac=1.0, random_state=seed)
        split_idx = int(len(group) * (1 - val_ratio))
        train_parts.append(group.iloc[:split_idx])
        val_parts.append(group.iloc[split_idx:])
    train_df = pd.concat(train_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df = pd.concat(val_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return train_df, val_df


def compute_binary_metrics(y_true: torch.Tensor, y_pred: torch.Tensor) -> Dict[str, float]:
    y_true = y_true.int()
    y_pred = y_pred.int()

    tp = int(((y_pred == 1) & (y_true == 1)).sum().item())
    fp = int(((y_pred == 1) & (y_true == 0)).sum().item())
    fn = int(((y_pred == 0) & (y_true == 1)).sum().item())
    tn = int(((y_pred == 0) & (y_true == 0)).sum().item())

    def safe_div(a: float, b: float) -> float:
        return a / b if b else 0.0

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    acc = safe_div(tp + tn, tp + tn + fp + fn)
    return {"acc": acc, "precision": precision, "recall": recall, "f1": f1}


def train_text_model(args):
    print("\n=== TEXT CLASSIFICATION TRAINING ===")
    os.makedirs(MODEL_DIR, exist_ok=True)

    text_df = pd.read_csv(TEXT_PATH, sep="\t")[["clean_title", "2_way_label"]].dropna()
    text_df.columns = ["text", "label"]
    text_df["label"] = text_df["label"].astype(int)
    if args.text_sample_size > 0 and len(text_df) > args.text_sample_size:
        text_df = text_df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(n=max(1, int(args.text_sample_size * len(g) / len(text_df))), random_state=42)
        )
        text_df = text_df.reset_index(drop=True)

    train_df, val_df = stratified_split(text_df, "label", args.val_ratio)
    print(f"Text rows -> train: {len(train_df)}, val: {len(val_df)}")

    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    train_ds = TextDataset(
        texts=train_df["text"].tolist(),
        labels=train_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    val_ds = TextDataset(
        texts=val_df["text"].tolist(),
        labels=val_df["label"].tolist(),
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=len(train_loader) * args.epochs)

    best_f1 = -1.0
    best_path = os.path.join(MODEL_DIR, "text_model.pt")

    for epoch in range(args.epochs):
        model.train()
        train_correct = train_total = 0
        train_loss_total = 0.0
        loop = tqdm(train_loader, desc=f"Text Epoch {epoch+1}/{args.epochs}")
        for batch in loop:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["label"])
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            preds = torch.argmax(outputs.logits, dim=1)
            train_correct += (preds == batch["label"]).sum().item()
            train_total += batch["label"].size(0)
            train_loss_total += loss.item()
            loop.set_postfix(loss=loss.item())

        train_acc = train_correct / train_total if train_total else 0.0
        train_loss = train_loss_total / len(train_loader) if len(train_loader) else 0.0

        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(DEVICE) for k, v in batch.items()}
                logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                preds = torch.argmax(logits, dim=1)
                all_preds.append(preds.cpu())
                all_labels.append(batch["label"].cpu())

        val_preds = torch.cat(all_preds) if all_preds else torch.tensor([], dtype=torch.int64)
        val_labels = torch.cat(all_labels) if all_labels else torch.tensor([], dtype=torch.int64)
        val_metrics = compute_binary_metrics(val_labels, val_preds) if len(val_labels) else {"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        print(
            f"Epoch {epoch+1}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_acc={val_metrics['acc']:.4f}, val_precision={val_metrics['precision']:.4f}, "
            f"val_recall={val_metrics['recall']:.4f}, val_f1={val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), best_path)
            print(f"✅ Saved best text model (val_f1={best_f1:.4f})")


class ImageDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["image_path"]
        label = int(row["label"])
        try:
            image = Image.open(path).convert("RGB")
            image = self.transform(image)
        except Exception:
            image = torch.zeros((3, 224, 224))
        return image, torch.tensor(label, dtype=torch.long)


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
        }


def train_image_model(args):
    print("\n=== IMAGE CLASSIFICATION TRAINING ===")
    os.makedirs(MODEL_DIR, exist_ok=True)

    img_df = pd.read_csv(TEXT_PATH, sep="\t")[["id", "2_way_label"]].dropna()
    img_df.columns = ["image_id", "label"]
    img_df["label"] = img_df["label"].astype(int)
    img_df["image_path"] = img_df["image_id"].apply(lambda x: os.path.join(IMAGE_DIR, f"{x}.jpg"))
    img_df = img_df[img_df["image_path"].apply(os.path.exists)].reset_index(drop=True)
    if args.image_sample_size > 0 and len(img_df) > args.image_sample_size:
        img_df = img_df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(n=max(1, int(args.image_sample_size * len(g) / len(img_df))), random_state=42)
        )
        img_df = img_df.reset_index(drop=True)

    train_df, val_df = stratified_split(img_df, "label", args.val_ratio)
    print(f"Image rows -> train: {len(train_df)}, val: {len(val_df)}")

    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    train_loader = DataLoader(ImageDataset(train_df, transform), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ImageDataset(val_df, transform), batch_size=args.batch_size, shuffle=False)

    model = resnet50(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_f1 = -1.0
    best_path = os.path.join(MODEL_DIR, "image_model.pt")

    for epoch in range(args.epochs):
        model.train()
        train_correct = train_total = 0
        train_loss_total = 0.0
        loop = tqdm(train_loader, desc=f"Image Epoch {epoch+1}/{args.epochs}")
        for images, labels in loop:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
            train_loss_total += loss.item()
            loop.set_postfix(loss=loss.item())

        train_acc = train_correct / train_total if train_total else 0.0
        train_loss = train_loss_total / len(train_loader) if len(train_loader) else 0.0

        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

        val_preds = torch.cat(all_preds) if all_preds else torch.tensor([], dtype=torch.int64)
        val_labels = torch.cat(all_labels) if all_labels else torch.tensor([], dtype=torch.int64)
        val_metrics = compute_binary_metrics(val_labels, val_preds) if len(val_labels) else {"acc": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        print(
            f"Epoch {epoch+1}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_acc={val_metrics['acc']:.4f}, val_precision={val_metrics['precision']:.4f}, "
            f"val_recall={val_metrics['recall']:.4f}, val_f1={val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), best_path)
            print(f"✅ Saved best image model (val_f1={best_f1:.4f})")


def main():
    args = parse_args()
    print(f"Using device: {DEVICE}")
    train_text_model(args)
    train_image_model(args)
    print("\n✅ Training complete. Best checkpoints saved to model/ directory.")


if __name__ == "__main__":
    main()
