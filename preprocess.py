"""
BERT-based ticket classifier with gradual unfreezing.

Gradual unfreezing: freeze all layers for first 2 epochs (train classifier head only),
then unfreeze last 4 BERT transformer layers. Prevents catastrophic forgetting
when fine-tuning on small datasets.
"""
import argparse
import pandas as pd
import numpy as np
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from preprocess import prepare_for_classification

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer, BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "bert-base-uncased"


class TicketDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def freeze_bert_layers(model, n_unfreeze_from_top=0):
    """Freeze all BERT layers; optionally unfreeze top N transformer layers."""
    for param in model.bert.parameters():
        param.requires_grad = False

    if n_unfreeze_from_top > 0:
        # unfreeze last N encoder layers
        n_layers = len(model.bert.encoder.layer)
        for layer in model.bert.encoder.layer[n_layers - n_unfreeze_from_top:]:
            for param in layer.parameters():
                param.requires_grad = True

    # always unfreeze pooler and classifier
    for param in model.bert.pooler.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True


def train(config_path="config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(cfg["data"]["tickets_path"])
    df = prepare_for_classification(df)

    categories = sorted(df["category"].unique())
    label2id = {c: i for i, c in enumerate(categories)}
    id2label  = {i: c for c, i in label2id.items()}
    df["label"] = df["category"].map(label2id)

    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )

    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    def tok(texts):
        return tokenizer(list(texts), truncation=True, padding=True,
                         max_length=128, return_tensors="pt")

    train_enc = tokenizer(list(train_df["clean_text"]), truncation=True,
                          padding=True, max_length=128)
    test_enc  = tokenizer(list(test_df["clean_text"]),  truncation=True,
                          padding=True, max_length=128)

    train_ds = TicketDataset(train_enc, list(train_df["label"]))
    test_ds  = TicketDataset(test_enc,  list(test_df["label"]))

    # class weights for imbalanced categories
    class_counts = train_df["label"].value_counts().sort_index().values
    class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float).to(DEVICE)

    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(categories),
        id2label=id2label, label2id=label2id
    ).to(DEVICE)

    total_epochs = cfg["training"]["epochs"]
    batch_size   = cfg["training"]["batch_size"]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-5)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=len(train_loader),
        num_training_steps=total_epochs * len(train_loader)
    )

    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

    for epoch in range(total_epochs):
        # gradual unfreezing: frozen for first 2 epochs, then unfreeze 4 layers
        if epoch == 0:
            freeze_bert_layers(model, n_unfreeze_from_top=0)
            print(f"Epoch {epoch+1}: classifier head only (BERT frozen)")
        elif epoch == 2:
            freeze_bert_layers(model, n_unfreeze_from_top=4)
            print(f"Epoch {epoch+1}: unfreezing last 4 BERT layers")

        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            out = model(**batch)
            loss = loss_fn(out.logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{total_epochs} | Loss: {total_loss/len(train_loader):.4f}")

    # evaluate
    model.eval()
    test_loader = DataLoader(test_ds, batch_size=64)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop("labels")
            preds = model(**batch).logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(classification_report(all_labels, all_preds, target_names=categories))

    os.makedirs("models", exist_ok=True)
    model.save_pretrained("models/bert_classifier")
    tokenizer.save_pretrained("models/bert_classifier")
    print("Saved → models/bert_classifier/")


def predict(texts, model_dir="models/bert_classifier"):
    from preprocess import clean_text
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir).to(DEVICE)
    model.eval()

    cleaned = [clean_text(t) for t in texts]
    enc = tokenizer(cleaned, truncation=True, padding=True,
                    max_length=128, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**enc).logits
    probs  = torch.softmax(logits, dim=-1).cpu().numpy()
    labels = probs.argmax(axis=1)
    return [model.config.id2label[l] for l in labels], probs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",   choices=["train", "predict"], default="train")
    parser.add_argument("--input",  default="data/support_tickets.csv")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if args.mode == "train":
        train(args.config)
    else:
        df = pd.read_csv(args.input)
        categories, probs = predict(df["text"].tolist())
        df["predicted_category"] = categories
        df["confidence"] = probs.max(axis=1)
        out = args.input.replace(".csv", "_classified.csv")
        df.to_csv(out, index=False)
        print(f"Classified {len(df)} tickets → {out}")
