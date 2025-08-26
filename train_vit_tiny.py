# train_vit_tiny.py
import os, random
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import transforms
from torchvision.datasets import CIFAR10, MNIST
from transformers import AutoImageProcessor, ViTForImageClassification
from typing import List

# -----------------------
# Config (tweak here)
# -----------------------
USE_MNIST = False  # set True for the ultra-light option
CLASSES = ['airplane','automobile','bird','cat','dog']  # 5 classes from CIFAR-10
TRAIN_SAMPLES_PER_CLASS = 200  # keep it small for CPU
VAL_SAMPLES_PER_CLASS   = 80
BATCH_SIZE = 16
EPOCHS_HEAD = 6      # head-only
EPOCHS_UNFREEZE = 1  # lightly unfreeze last block
LR = 1e-3
SEED = 42
DEVICE = "cpu"  # force CPU

random.seed(SEED)
torch.manual_seed(SEED)

# -----------------------
# Data
# -----------------------
if USE_MNIST:
    # Map MNIST digits (0..9) to a smaller label set for demo (e.g., 0..4)
    keep_labels = list(range(5))
    def make_tf():
        return transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3,1,1)),  # 1ch -> 3ch
        ])
    trainset_full = MNIST(root="./data", train=True, download=True, transform=make_tf())
    valset_full   = MNIST(root="./data", train=False, download=True, transform=make_tf())
    # filter subsets
    def filter_by_labels(ds, labels, per_class):
        idxs = []
        counts = {l:0 for l in labels}
        for i in range(len(ds)):
            _, y = ds[i]
            if y in labels and counts[y] < per_class:
                idxs.append(i)
                counts[y] += 1
            if all(counts[l] >= per_class for l in labels):
                break
        return Subset(ds, idxs), labels
    trainset, label_ids = filter_by_labels(trainset_full, keep_labels, 1000 // len(keep_labels))
    valset,   _         = filter_by_labels(valset_full, keep_labels, 200 // len(keep_labels))
    id2label = {i:str(i) for i in keep_labels}
    label2id = {v:k for k,v in id2label.items()}

else:
    # CIFAR-10 mini: keep 5 classes
    class_to_keep = CLASSES
    # transforms: ViT expects 224 & [0,1] then processor will normalize
    tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])
    train_full = CIFAR10(root="./data", train=True, download=True, transform=tf)
    val_full   = CIFAR10(root="./data", train=False, download=True, transform=tf)

    # Map CIFAR10 class names to IDs
    full_classes: List[str] = train_full.classes
    keep_ids = [full_classes.index(c) for c in class_to_keep]

    def make_subset(ds, ids_to_keep, per_class):
        idxs = []
        counts = {cid:0 for cid in ids_to_keep}
        for i in range(len(ds)):
            _, y = ds[i]
            if y in ids_to_keep and counts[y] < per_class:
                idxs.append(i)
                counts[y] += 1
            if all(counts[cid] >= per_class for cid in ids_to_keep):
                break
        return Subset(ds, idxs)

    trainset = make_subset(train_full, keep_ids, TRAIN_SAMPLES_PER_CLASS)
    valset   = make_subset(val_full, keep_ids, VAL_SAMPLES_PER_CLASS)

    # label maps only for kept classes; reindex to 0..K-1
    id2label = {i: class_to_keep[i] for i in range(len(class_to_keep))}
    label2id = {v:k for k,v in id2label.items()}

    # Wrap to remap labels from CIFAR IDs -> compact range 0..K-1
    class RemapLabels(torch.utils.data.Dataset):
        def __init__(self, subset, full_ds, keep_ids, label2compact):
            self.subset = subset
            self.full_ds = full_ds
            self.keep_ids = keep_ids
            self.label2compact = label2compact
            self.id_map = {orig: i for i,orig in enumerate(keep_ids)}
        def __len__(self): return len(self.subset)
        def __getitem__(self, idx):
            x, y_orig = self.subset[idx]
            y = self.id_map[y_orig]
            return x, y

    trainset = RemapLabels(trainset, train_full, keep_ids, label2id)
    valset   = RemapLabels(valset,   val_full,   keep_ids, label2id)

train_loader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader   = DataLoader(valset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

num_labels = len(id2label)
print(f"Classes: {id2label}")

# -----------------------
# Model (DeiT-Tiny)
# -----------------------
# Small + friendly for CPU
MODEL_NAME = "facebook/deit-tiny-patch16-224"
processor = AutoImageProcessor.from_pretrained(MODEL_NAME, use_fast=True)
model = ViTForImageClassification.from_pretrained(
    MODEL_NAME,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,  # <-- IMPORTANT
)

model.to(DEVICE)

# -----------------------
# Helpers
# -----------------------
def evaluate(model):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            # processor expects [0,1] floats; we already have tensors
            enc = processor(
                images=[img for img,_ in [(x[i], y[i]) for i in range(x.size(0))]],
                return_tensors="pt",
                do_resize=False,        # <-- we already did Resize(224)
                do_center_crop=False,   # <-- no need
                do_rescale=False,       # <-- we already have [0,1] tensors
                do_normalize=True       # <-- let processor apply mean/std
            )
            pixel_values = enc["pixel_values"].to(DEVICE)
            logits = model(pixel_values=pixel_values).logits
            pred = logits.argmax(dim=-1).cpu()
            correct += (pred == y).sum().item()
            total += y.size(0)
    acc = correct / total if total > 0 else 0.0
    return acc

def train_one_epoch(model, optimizer, epoch, train_head_only=False):
    model.train()
    if train_head_only:
        for n,p in model.named_parameters():
            p.requires_grad = ("classifier" in n)
    total_loss, correct, total = 0.0, 0, 0

    for step, (x, y) in enumerate(train_loader):
        enc = processor(
            images=[x[i] for i in range(x.size(0))],
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
            do_rescale=False,
            do_normalize=True
        )
        pixel_values = enc["pixel_values"].to(DEVICE)
        y = y.to(DEVICE).long()  # ensure correct dtype

        out = model(pixel_values=pixel_values, labels=y)
        loss = out.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = out.logits.argmax(dim=-1)
        correct += (pred.cpu() == y.cpu()).sum().item()
        total += y.size(0)

        if (step+1) % 20 == 0:
            print(f"Epoch {epoch} | step {step+1}/{len(train_loader)} | loss {total_loss/(step+1):.4f} | train_acc {(correct/total)*100:.2f}%")

    return total_loss / max(1, len(train_loader))


if __name__ == "__main__":
    # -----------------------
    # Phase 1: train head only
    # -----------------------
    for n,p in model.named_parameters():
        p.requires_grad = False
    for n,p in model.named_parameters():
        if "classifier" in n:
            p.requires_grad = True

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

    print("==> Phase 1: training head only")
    for epoch in range(1, EPOCHS_HEAD+1):
        loss = train_one_epoch(model, optimizer, epoch, train_head_only=True)
        acc = evaluate(model)
        print(f"[Head] epoch {epoch}: loss={loss:.4f}  val_acc={acc*100:.2f}%")

    # -----------------------
    # Phase 2: unfreeze last block lightly
    # -----------------------
    print("==> Phase 2: unfreezing last transformer block (light finetune)")
    # find last encoder block
    last_block = model.vit.encoder.layer[-1]
    for p in last_block.parameters():
        p.requires_grad = True
    # keep classifier on
    for n,p in model.named_parameters():
        if "classifier" in n:
            p.requires_grad = True

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR/3)

    for epoch in range(1, EPOCHS_UNFREEZE+1):
        loss = train_one_epoch(model, optimizer, epoch)
        acc = evaluate(model)
        print(f"[Unfreeze] epoch {epoch}: loss={loss:.4f}  val_acc={acc*100:.2f}%")

    # Save
    os.makedirs("checkpoints", exist_ok=True)
    model.save_pretrained("checkpoints/deit_tiny_cifarmini")
    processor.save_pretrained("checkpoints/deit_tiny_cifarmini")
    print("Saved to checkpoints/deit_tiny_cifarmini")
