import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# 1. Reproducibility Rules
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")

# 2. Transforms
evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(
        50,
        interpolation=transforms.InterpolationMode.NEAREST,
    ),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# 3. Model Definition
class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)

def run_epochs(model, train_loader, eval_loader, criterion, optimizer, epochs=10):
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": [],
    }

    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # Evaluation phase
        model.eval()
        eval_running_loss = 0.0
        eval_correct = 0
        eval_total = 0

        with torch.no_grad():
            for images, labels in eval_loader:
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)

                logits = model(images)
                loss = criterion(logits, labels)

                eval_running_loss += loss.item() * images.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                eval_correct += (preds == labels).sum().item()
                eval_total += labels.size(0)

        eval_loss = eval_running_loss / eval_total
        eval_acc = eval_correct / eval_total

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["evaluation_loss"].append(eval_loss)
        history["evaluation_accuracy"].append(eval_acc)

        print(
            f"Epoch {epoch+1:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Eval Loss: {eval_loss:.4f}, Eval Acc: {eval_acc:.4f}"
        )

    return history

if __name__ == "__main__":
    # Adjust directory names if extracted directly into train/ and test/
    base_dir = "data" if os.path.exists("data/train") else "."
    train_dir = os.path.join(base_dir, "train")
    eval_dir = os.path.join(base_dir, "test")

    # Datasets & Loaders (Baseline)
    train_dataset = datasets.ImageFolder(train_dir, transform=evaluation_transform)
    evaluation_dataset = datasets.ImageFolder(eval_dir, transform=evaluation_transform)

    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=20,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )
    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=20,
        shuffle=False,
        num_workers=0,
    )

    model = HairModel().to(device)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

    print("\n--- Training Baseline (10 Epochs) ---")
    history_baseline = run_epochs(model, train_loader, evaluation_loader, criterion, optimizer, epochs=10)
    with open("history_baseline.json", "w") as f:
        json.dump(history_baseline, f, indent=2)

    # Datasets & Loaders (Augmented) - keep same model, optimizer, and loader_generator
    train_dataset_aug = datasets.ImageFolder(train_dir, transform=train_transform_augmented)
    train_loader_aug = DataLoader(
        train_dataset_aug,
        batch_size=20,
        shuffle=True,
        num_workers=0,
        generator=loader_generator,
    )

    print("\n--- Training Augmented (10 Additional Epochs) ---")
    history_augmented = run_epochs(model, train_loader_aug, evaluation_loader, criterion, optimizer, epochs=10)
    with open("history_augmented.json", "w") as f:
        json.dump(history_augmented, f, indent=2)

    # Calculate Homework Metrics
    q3_median_train_acc = np.median(history_baseline["train_accuracy"])
    q4_std_train_loss = np.std(history_baseline["train_loss"], ddof=0)
    q5_mean_eval_loss = np.mean(history_augmented["evaluation_loss"])
    q6_mean_last5_eval_acc = np.mean(history_augmented["evaluation_accuracy"][-5:])

    print("\n=== HOMEWORK ANSWERS ===")
    print(f"Q3 (Median train_accuracy baseline): {q3_median_train_acc:.2f} (raw: {q3_median_train_acc:.4f})")
    print(f"Q4 (Pop std train_loss baseline):    {q4_std_train_loss:.3f} (raw: {q4_std_train_loss:.4f})")
    print(f"Q5 (Mean eval_loss augmented):       {q5_mean_eval_loss:.3f} (raw: {q5_mean_eval_loss:.4f})")
    print(f"Q6 (Mean last 5 eval_acc augmented): {q6_mean_last5_eval_acc:.2f} (raw: {q6_mean_last5_eval_acc:.4f})")