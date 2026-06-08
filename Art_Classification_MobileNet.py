import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from torch import nn
from torchinfo import summary
from torchvision.transforms import v2
from tqdm import tqdm


if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print("device =", device)


SEED_NO = 100

NUM_EPOCH = 5
BATCH_SIZE = 16 # change if too much
NUM_WORKERS = 0

IMG_SIZE = 224
CHANNELS = 3

RUN_TRAINING = True
RUN_DEBUG_PREDICTIONS = False
SHOW_PLOTS = True

RUN_TAG = "mobilenet_v3_small_transfer"
RUN_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_NAME = f"{RUN_TIME}_{RUN_TAG}"

RUNS_DIR = Path("runs")
RUNS_DIR.mkdir(exist_ok=True)

RUN_DIR = RUNS_DIR / RUN_NAME
RUN_DIR.mkdir(exist_ok=True)

PLOTS_DIR = RUN_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

CHECKPOINT_PATH = RUN_DIR / "best_model.pth"
CONFIG_PATH = RUN_DIR / "config.json"
SUMMARY_PATH = RUN_DIR / "run_summary.json"
EXPERIMENT_LOG_PATH = RUNS_DIR / "experiment_log.csv"

print(f"NUM_WORKERS = {NUM_WORKERS}")
print(f"RUN_NAME = {RUN_NAME}")

dataset_dir = (
    "/Users/wizrdm/Desktop/UEL/CN7023 Artificial Intelligence/"
    "ai_art_classification_labeled")

print(f"Dataset directory:\t {dataset_dir}")

def renameLabels(label: str) -> str:
    """Make folder labels easier to read in output."""
    return label.replace("_", " ").title()

def randomSeed(seed_number: int):
    """Set random seeds for reproducibility."""
    random.seed(seed_number)
    np.random.seed(seed_number)
    torch.manual_seed(seed_number)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_number)

randomSeed(SEED_NO)

dataset_base = torchvision.datasets.ImageFolder(dataset_dir, transform=None)

classes = [renameLabels(name) for name in dataset_base.classes]

print("The original content of AI & Non-AI Dataset")
print(f"Number of images: {len(dataset_base)}")
print(f"Number of classes: {len(dataset_base.classes)}")
print("Classes:")
print(classes)

split_ratio = [0.7, 0.15, 0.15]

split_generator = torch.Generator().manual_seed(SEED_NO)
train_subset, val_subset, test_subset = torch.utils.data.random_split(
    dataset_base,
    split_ratio,
    generator=split_generator,)

print("Size of training data: ", len(train_subset))
print("Size of validation data:", len(val_subset))
print("Size of test data:      ", len(test_subset))


# ---------------------------------------------------------------------------
# MobileNetV3 Small transforms

mobilenet_weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT

eval_transform = mobilenet_weights.transforms()
print("Evaluation transform:")
print(eval_transform)

# Training transform: augmentation + ImageNet normalization
train_transform = v2.Compose([
    v2.RandomResizedCrop(
        size=(IMG_SIZE, IMG_SIZE),
        scale=(0.8, 1.0),
        antialias=True,),
    v2.RandomHorizontalFlip(p=0.5),
    v2.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.1,
        hue=0.02,),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],),])

class TransformedSubset(torch.utils.data.Dataset):
    """Apply a transform to an existing random_split subset."""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        x, y = self.subset[index]

        if self.transform:
            x = self.transform(x)

        return x, y

train_data = TransformedSubset(train_subset, transform=train_transform)
val_data = TransformedSubset(val_subset, transform=eval_transform)
test_data = TransformedSubset(test_subset, transform=eval_transform)

train_dataloader = torch.utils.data.DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,)

val_dataloader = torch.utils.data.DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,)

test_dataloader = torch.utils.data.DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,)

print(f"Batch size = {BATCH_SIZE}")
print(
    f"Training data size:   {len(train_dataloader.dataset)}"
    f"\t= {len(train_dataloader)} batches."
)
print(
    f"Validation data size: {len(val_dataloader.dataset)}"
    f"\t= {len(val_dataloader)} batches."
)
print(
    f"Test data size:       {len(test_dataloader.dataset)}"
    f"\t= {len(test_dataloader)} batches."
)


# ---------------------------------------------------------------------------
# Helpers

def save_run_config(extra=None):
    config = {
        "run_name": RUN_NAME,
        "run_tag": RUN_TAG,
        "device": device,
        "seed": SEED_NO,
        "num_epoch": NUM_EPOCH,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "img_size": IMG_SIZE,
        "channels": CHANNELS,
        "dataset_dir": str(dataset_dir),
        "classes": classes,
        "train_size": len(train_data),
        "val_size": len(val_data),
        "test_size": len(test_data),}

    if extra is not None:
        config.update(extra)

    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

def append_experiment_log(row_dict):
    file_exists = EXPERIMENT_LOG_PATH.exists()

    with open(EXPERIMENT_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row_dict.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(row_dict)

def train_1Epoch(
    device: torch.device,
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,):

    model.train()

    running_loss = 0.0
    running_correct = 0

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        y_predict = model(X)
        loss = loss_fn(y_predict, y)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        y_predict_label = torch.argmax(y_predict, dim=1)
        running_correct += torch.eq(y, y_predict_label).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = running_correct / len(dataloader.dataset)

    return epoch_loss, epoch_accuracy

def eval_1Epoch(
    device: torch.device,
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,):

    model.eval()

    running_loss = 0.0
    running_correct = 0

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            y_predict = model(X)
            loss = loss_fn(y_predict, y)

            running_loss += loss.item()

            y_predict_label = torch.argmax(y_predict, dim=1)
            running_correct += torch.eq(y, y_predict_label).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = running_correct / len(dataloader.dataset)

    return epoch_loss, epoch_accuracy

def trainAll(
    device: torch.device,
    model: nn.Module,
    train_dataloader: torch.utils.data.DataLoader,
    eval_dataloader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    extra_config=None,):

    start_train = time.time()

    results = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "best_val_accuracy": 0.0,
        "best_epoch": -1,
        "checkpoint_path": str(CHECKPOINT_PATH),
        "time_spent_min": 0.0,}

    model.to(device)

    print(f"Starting training on {device} device.")

    save_run_config(extra=extra_config)

    best_val_accuracy = 0.0

    for epoch_index in tqdm(range(epochs)):
        epoch_number = epoch_index + 1

        print(f"\nEpoch {epoch_number}/{epochs} - train start")
        train_loss, train_accuracy = train_1Epoch(
            device=device,
            model=model,
            dataloader=train_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,)

        print(f"Epoch {epoch_number}/{epochs} - validation start")
        val_loss, val_accuracy = eval_1Epoch(
            device=device,
            model=model,
            dataloader=eval_dataloader,
            loss_fn=loss_fn,)

        results["train_loss"].append(train_loss)
        results["train_accuracy"].append(train_accuracy)
        results["val_loss"].append(val_loss)
        results["val_accuracy"].append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            results["best_val_accuracy"] = val_accuracy
            results["best_epoch"] = epoch_number

            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch_index,
                "best_val_acc": best_val_accuracy,
                "img_size": IMG_SIZE,
                "classes": classes,
                "run_name": RUN_NAME,
                "run_tag": RUN_TAG,
                "model_type": "mobilenet_v3_small_transfer",
            }, CHECKPOINT_PATH)

            print(f"Saved new best checkpoint: val_acc={best_val_accuracy:.4f}")

        print(
            f"Epoch: {epoch_number}/{epochs}, training: loss = {train_loss:.4f} "
            f"\t accuracy = {train_accuracy:.3%}")

        print(
            f"Epoch: {epoch_number}/{epochs}, validation: loss = {val_loss:.4f} "
            f"\t accuracy = {val_accuracy:.3%}")

    end_train = time.time()
    time_spent = (end_train - start_train) / 60

    results["time_spent_min"] = time_spent

    print(f"Time spent: {time_spent:.2f} minutes")

    with open(SUMMARY_PATH, "w") as f:
        json.dump(results, f, indent=4)

    return results

def plotComparison(
    list1: list,
    label1: str,
    list2: list,
    label2: str,
    title: str,
    y_label: str,
    save_name: str,):

    steps = len(list1)
    x = np.linspace(1, steps, num=steps, endpoint=True)

    fig, ax = plt.subplots(dpi=120)

    line1, = ax.plot(x, list1)
    line2, = ax.plot(x, list2)

    ax.set_xlabel("Epoch", fontweight="bold")
    ax.set_ylabel(y_label, fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.legend(handles=[line1, line2], labels=[label1, label2], loc="best")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / save_name, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)

def collect_predictions(model, dataloader, device):

    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            preds = torch.argmax(logits, dim=1)

            y_true.extend(y.cpu().numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())

    return y_true, y_pred

def save_confusion_outputs(model, dataloader, device, class_names):

    y_true, y_pred = collect_predictions(model, dataloader, device)

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)

    plt.title("MobileNetV3 Small Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "mobilenet_confusion_matrix.png", bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,)

    with open(RUN_DIR / "mobilenet_classification_report.txt", "w") as f:
        f.write(report)

    print("\nClassification Report:")
    print(report)

def predictImage(
    model: nn.Module,
    image_path: str,
    label_list: list,
    transform=None,
    device: torch.device = device,):

    image = Image.open(image_path).convert("RGB")

    if transform:
        image_tensor = transform(image)
    else:
        image_tensor = v2.Compose([
            v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ])(image)

    model.to(device)
    model.eval()

    with torch.inference_mode():
        img_tensor = image_tensor.unsqueeze(dim=0).to(device)
        pred_logit = model(img_tensor)

        pred_prob = torch.softmax(pred_logit, dim=1)
        max_prob = pred_prob.max()

        pred_id = torch.argmax(pred_prob, dim=1).item()
        label_str = label_list[pred_id]

        print("Prediction probability for each class:", pred_prob)

    plt.imshow(image)
    plt.title(f"Prediction: {label_str}\nProbability = {max_prob:.2%}")
    plt.axis(False)

    if SHOW_PLOTS:
        plt.show()

    plt.close()

def get_random_image_from_class(dataset, class_index):
    """Pick a random image path from a class in the ImageFolder dataset."""
    class_samples = [
        path for path, label in dataset.samples
        if label == class_index]

    if not class_samples:
        raise ValueError(f"No image files found for class index {class_index}")

    return random.choice(class_samples)

# ---------------------------------------------------------------------------
# Model setup: Pretrained MobileNetV3 Small

mobilenet_model = torchvision.models.mobilenet_v3_small(
    weights=mobilenet_weights
).to(device)

# Freeze pretrained feature extractor.
for param in mobilenet_model.parameters():
    param.requires_grad = False

# Replace ImageNet classifier head with a 2-class head.
in_features = mobilenet_model.classifier[-1].in_features
mobilenet_model.classifier[-1] = nn.Linear(
    in_features=in_features,
    out_features=len(classes),
).to(device)

# Optional partial fine-tuning:
# Unfreeze final feature block
for param in mobilenet_model.features[-1].parameters():
    param.requires_grad = True

print("\nMobileNetV3 Small model summary:")
summary(
    model=mobilenet_model,
    input_size=(BATCH_SIZE, CHANNELS, IMG_SIZE, IMG_SIZE),
    col_names=["input_size", "output_size", "num_params", "trainable"],
    col_width=20,
    row_settings=["var_names"],)

loss_fn = torch.nn.CrossEntropyLoss()

optimizer_mobilenet = torch.optim.Adam(
    params=filter(lambda p: p.requires_grad, mobilenet_model.parameters()),
    lr=1e-4,
    betas=(0.9, 0.999),
    weight_decay=0.01,)

randomSeed(SEED_NO)

# ---------------------------------------------------------------------------
# Training, validation, testing, and logging

if RUN_TRAINING:
    mobilenet_results = trainAll(
        device=device,
        model=mobilenet_model,
        train_dataloader=train_dataloader,
        eval_dataloader=val_dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer_mobilenet,
        epochs=NUM_EPOCH,
        extra_config={
            "model_type": "mobilenet_v3_small_transfer",
            "pretrained_weights": str(mobilenet_weights),
            "trainable_strategy": "classifier head + final feature block",},)

    plotComparison(
        mobilenet_results["train_loss"],
        "Train Loss",
        mobilenet_results["val_loss"],
        "Validation Loss",
        "MobileNetV3 Small Loss Per Epoch",
        "Loss",
        "mobilenet_loss_curve.png",)

    plotComparison(
        mobilenet_results["train_accuracy"],
        "Train Accuracy",
        mobilenet_results["val_accuracy"],
        "Validation Accuracy",
        "MobileNetV3 Small Accuracy Per Epoch",
        "Accuracy",
        "mobilenet_accuracy_curve.png",)

    # Load the best checkpoint before final test evaluation.
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    mobilenet_model.load_state_dict(checkpoint["model_state_dict"])

    print(
        f"Loaded best MobileNet checkpoint from epoch {checkpoint['epoch'] + 1} "
        f"with val_acc={checkpoint['best_val_acc']:.4f}")

    test_loss_mobilenet, test_accuracy_mobilenet = eval_1Epoch(
        device=device,
        model=mobilenet_model,
        dataloader=test_dataloader,
        loss_fn=loss_fn,)

    print(f"MobileNetV3 Small test loss: {test_loss_mobilenet:.4f}")
    print(f"MobileNetV3 Small accuracy on test data: {test_accuracy_mobilenet:.3%}")

    save_confusion_outputs(
        mobilenet_model,
        test_dataloader,
        device,
        classes,)

    append_experiment_log({
        "run_name": RUN_NAME,
        "run_tag": RUN_TAG,
        "model_type": "mobilenet_v3_small_transfer",
        "seed": SEED_NO,
        "epochs": NUM_EPOCH,
        "batch_size": BATCH_SIZE,
        "img_size": IMG_SIZE,
        "optimizer": type(optimizer_mobilenet).__name__,
        "learning_rate": optimizer_mobilenet.param_groups[0]["lr"],
        "train_acc_last": mobilenet_results["train_accuracy"][-1],
        "val_acc_last": mobilenet_results["val_accuracy"][-1],
        "best_val_acc": mobilenet_results["best_val_accuracy"],
        "best_epoch": mobilenet_results["best_epoch"],
        "test_loss": test_loss_mobilenet,
        "test_acc": test_accuracy_mobilenet,
        "runtime_min": mobilenet_results["time_spent_min"],
        "checkpoint_path": str(CHECKPOINT_PATH),
        "notes": (
            "pretrained MobileNetV3 Small, classifier head + final feature block"
        ),})

else:
    print("RUN_TRAINING is False, so training was skipped.")


# ---------------------------------------------------------------------------
# Optional debug predictions

if RUN_DEBUG_PREDICTIONS:
    # Predict one random image from each class.
    for class_index, class_name in enumerate(classes):
        image_path = get_random_image_from_class(dataset_base, class_index)
        print(f"\nRandom prediction for class: {class_name}")
        print(f"Image path: {image_path}")

        predictImage(
            model=mobilenet_model,
            image_path=image_path,
            label_list=classes,
            transform=eval_transform,
            device=device,)


save_run_config(extra={
    "model_type": "mobilenet_v3_small_transfer",
    "final_status": "completed" if RUN_TRAINING else "training_skipped",
})