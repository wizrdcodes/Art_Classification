import torch
import torchvision
import os
import csv
import json
import time
import matplotlib.pyplot as plt
import numpy as np
import random
from datetime import datetime
from PIL import Image
from pathlib import Path
from fontTools.misc.classifyTools import classify
from tqdm import tqdm
from torch import nn
from torchinfo import summary
from torchvision.transforms import v2
from sklearn.metrics import (confusion_matrix, classification_report,
    ConfusionMatrixDisplay)

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"
print("device =", device)

### Global VARIABLES ###
SEED_NO = 100

# Hyper-parameters configs
NUM_EPOCH = 7

BATCH_SIZE = 4 # 32 uses too much memory for Macbook Pro
# NUM_WORKERS = min(4, os.cpu_count() or 1)
NUM_WORKERS = 0
IMG_SIZE = 224 # 512 original, 224 for faster training
H = IMG_SIZE
W = IMG_SIZE
PATCH_SIZE = 16
CHANNELS = 3

RUN_TRAINING = True
SHOW_DEBUG_PLOTS = False
RUN_DEBUG_PREDICTIONS = False

RUNS_DIR = Path("runs")
RUNS_DIR.mkdir(exist_ok=True)

RUN_TAG = "pretrained_transfer"   # change manually
RUN_TIME = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_NAME = f"{RUN_TIME}_{RUN_TAG}"

RUN_DIR = RUNS_DIR / RUN_NAME
RUN_DIR.mkdir(exist_ok=True)

PLOTS_DIR = RUN_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

CHECKPOINT_PATH = RUN_DIR / "best_model.pth"
CONFIG_PATH = RUN_DIR / "config.json"
SUMMARY_PATH = RUN_DIR / "run_summary.json"
EXPERIMENT_LOG_PATH = RUNS_DIR / "experiment_log.csv"

print(f"NUM_WORKERS= {NUM_WORKERS}")

# Location of dataset
dataset_dir = ('/Users/wizrdm/Desktop/UEL/CN7023 Artificial Intelligence/'
               'ai_art_classification_labeled')

print(f"Dataset directory: \t\t {dataset_dir}")

# torchvision.transforms.v2 Need torchvision version >= 0.15
transform_original = v2.Compose([
        v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),])
print(transform_original)

# Stanford Dogs Dataset
dataset_original = torchvision.datasets.ImageFolder(dataset_dir,
                                                    transform=transform_original)
print("The original content of AI & Non-AI Dataset")
print(f"Number of images: {len(dataset_original)}")
print(f"Number of classes: {len(dataset_original.classes)}")

# Get classes in the original dataset
# Rename class name
def renameLabels(label):
    return label.replace("_", " ").title()

classes = []
for name in dataset_original.classes:
    classes.append(renameLabels(name))

print("Classes:")
print(classes)

# Random rotation
transform2 = v2.Compose([
        v2.RandomHorizontalFlip(p=1), # flip images
        v2.RandomRotation(degrees=(-30,30)),  # from -degree to +degree
        v2.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE),
        # lower & upder bounds for the random area of the crop, before resizing:
                             scale=(0.6, 0.9),
                             antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),])

# Random perspective and crop
transform3 = v2.Compose([
        v2.RandomPerspective(distortion_scale=0.4, p=1),
        v2.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE),
                             scale=(0.5, 0.8),
                             antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),])

def show1Image(img, img_title, save_name=None, fig_size=(3, 3)):
    # Convert format from (C,H,W) to (H,W,C) for matplotlib
    img = img.permute(1, 2, 0)

    fig, ax = plt.subplots(figsize=fig_size, dpi=120)
    ax.imshow(img)
    ax.set_title(img_title)
    ax.axis("off")
    fig.tight_layout()

    if save_name:
        fig.savefig(PLOTS_DIR / save_name, bbox_inches="tight")

    plt.show()
    plt.close(fig)

# Examples of data augmentation
if SHOW_DEBUG_PLOTS:
    img_before = torchvision.io.read_image('/Users/wizrdm/Desktop/UEL/CN7023 '
        'Artificial Intelligence/ai_art_classification_labeled/AI_GENERATED/9.jpg')
    img_after2_list = [transform2(img_before) for _ in range(2)]
    img_after3_list = [transform3(img_before) for _ in range(2)]

    show1Image(img_before, "Original Image", "sample_original.png")
    show1Image(img_after2_list[0], "Random Rotation + Crop 1", "sample_augmented_rotation_1.png")
    show1Image(img_after2_list[1], "Random Rotation + Crop 2", "sample_augmented_rotation_2.png")
    show1Image(img_after3_list[0], "Random Perspective + Crop 1", "sample_augmented_perspective_1.png")
    show1Image(img_after3_list[1], "Random Perspective + Crop 2", "sample_augmented_perspective_2.png")

# Augmenting dataset
dataset2 = torchvision.datasets.ImageFolder(dataset_dir, transform=transform2)
dataset3 = torchvision.datasets.ImageFolder(dataset_dir, transform=transform2)
dataset4 = torchvision.datasets.ImageFolder(dataset_dir, transform=transform3)
dataset5 = torchvision.datasets.ImageFolder(dataset_dir, transform=transform3)

# dataset = torch.utils.data.ConcatDataset([dataset_original, dataset2,
#                               dataset3, dataset4, dataset5])
dataset = dataset_original # Using original dataset (dataset = dataset_original)

# print(f"In the original dataset, number of images: {len(dataset_original)}")
# print(f"After data augmentation, number of images: {len(dataset)}")

torch.manual_seed(SEED_NO)
split_ratio = [0.7, 0.15, 0.15]
train_data, val_data, test_data = torch.utils.data.random_split(dataset, split_ratio)

print("Size of training data: ", len(train_data))
print("Size of validation data: ", len(val_data))
print("Size of test data: ", len(test_data))

# Create dataloaders
train_dataloader = torch.utils.data.DataLoader(train_data,
                              batch_size=BATCH_SIZE,
                              shuffle=True,
                              num_workers=NUM_WORKERS)

val_dataloader = torch.utils.data.DataLoader(val_data,
                              batch_size=BATCH_SIZE,
                              shuffle=False,
                              num_workers=NUM_WORKERS)

test_dataloader = torch.utils.data.DataLoader(test_data,
                              batch_size=BATCH_SIZE,
                              shuffle=False,
                              num_workers=NUM_WORKERS)

print(f"Batch size = {BATCH_SIZE}")
print(f"Training data size:   {len(train_dataloader.dataset)}\t= {len(
    train_dataloader)} batches.")
print(f"Validation data size: {len(val_dataloader.dataset)}\t= {len(
    val_dataloader)} batches.")
print(f"Test data size:       {len(test_dataloader.dataset)}\t= {len(
    test_dataloader)} batches.")

# Plot random images in grids
if SHOW_DEBUG_PLOTS:
    rows = 4
    cols = 4

    fig, axs = plt.subplots(rows, cols, figsize=(15,15))
    fig.suptitle("Random Samples", fontsize=20)

    random_list = random.sample(range(len(train_data)), (rows * cols))
    for i, ax in zip(random_list, axs.flat):
        img_tensor, name_id = train_data[i]
        img = v2.ToPILImage()(img_tensor)
        # breed_name = renameLabels(dataset.classes[name_id])
        class_name = classes[name_id]
        ax.axis("off")
        ax.set_title(f"{i}. \n {class_name}")
        ax.imshow(img)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "random_sample_grid.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)

def getNumsOfPatches(height, width, patch_size):
    return int((height * width) / (patch_size**2))

nums_patches = getNumsOfPatches(H, W, PATCH_SIZE)
print(f"Number of patches in the image ({H} * {W}) = {nums_patches}")

# the dimension for the input embedding & the ouput embedding
embedding_input_dim = (H, W, CHANNELS)
embedding_output_dim = (nums_patches, (PATCH_SIZE **2) * CHANNELS)
print("Dimension of the input embedding: \t", embedding_input_dim)
print("Dimension of the output embedding: \t", embedding_output_dim)

# random_id = random.randint(0, len(train_data))
# sample, sample_id = train_data[random_id]

# Get a batch of images
sample_batch, label_batch = next(iter(train_dataloader))

# Get a single image from the batch
sample, sample_id = sample_batch[0], label_batch[0]
sample_name = classes[sample_id]

if SHOW_DEBUG_PLOTS:
    print("Sample input image from dataset")
    show1Image(sample, sample_name)

    # Draw the patches-divided sample (512 x 512 / 16 x 16)
    print("Divide the input image into patches. Each image patch size is 16 x 16.")
    print("The class = ", sample_name)

assert IMG_SIZE % PATCH_SIZE == 0, "Image size must be divisible by patch size"

# Plot the patches in a grid
if SHOW_DEBUG_PLOTS:
    fig, axs = plt.subplots(nrows=IMG_SIZE // PATCH_SIZE,
                            ncols=IMG_SIZE // PATCH_SIZE,
                            figsize=(10, 10),
                            sharex=True,
                            sharey=True)

    sample_permuted = sample.permute(1, 2, 0)

    # Loop through height and width of image
    for i, patch_h in enumerate(range(0, IMG_SIZE, PATCH_SIZE)):
        for j, patch_w in enumerate(range(0, IMG_SIZE, PATCH_SIZE)):
            img1 = sample_permuted[
                patch_h: patch_h + PATCH_SIZE,
                patch_w: patch_w + PATCH_SIZE,
                :
            ]

            axs[i, j].imshow(img1)
            axs[i, j].set_ylabel(
                i + 1,
                rotation="horizontal",
                horizontalalignment="right",
                verticalalignment="center"
            )
            axs[i, j].set_xlabel(j + 1)
            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
            axs[i, j].label_outer()

    fig.suptitle(f"{sample_name} -> Patchified", fontsize=24)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sample_patch_grid.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)

class PatchEmbedding(nn.Module):
    """
    Convert image to patches, and turn patched-images into 1D flattern embeddings.
    parameters:
    -----------
    channels: int, number of color channels
    image_size: int, image height & width (assume it is a sqaure image)
    patch_size: int, patch height & width (assume it is a sqaure patch)
    embedding_dim: int, the dimension of the learable embedding
    """

    def __init__(self, channels=3, image_size=IMG_SIZE, patch_size=16,
                 embedding_dim=768):
        super().__init__()
        assert (image_size % patch_size == 0), ("Image size should be an integer "
                                                "multiple of patch size.")

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        # Use nn.Conv2d to convert image to patches
        self.divider = nn.Conv2d(in_channels=channels,
                                 out_channels=embedding_dim,
                                 kernel_size=patch_size,
                                 stride=patch_size,
                                 padding=0)

        # Flatten the last two dimension (image_size, image_size) into one dimesion
        self.flatten = nn.Flatten(start_dim=2, end_dim=3)

    def forward(self, x):
        """
        Forward pass.
        parameters:
        -----------
        x : torch.Tensor, shape=(num_samples, channel, image_size, image_size)
        Return: torch.Tensor, shape=(num_samples, num_patches, embedding_dimension)
        """
        x = self.divider(x)
        x = self.flatten(x)  # (num_samples, embedding_dimension, num_patches)
        x = x.transpose(1, 2)  # (num_samples, num_patches, embedding_dimension)
        # [num_samples, P^2 * C, N] -> [num_samples, N, P^2 * C]
        return x

# Test the PatchEmbedding class on single image
patched = PatchEmbedding(channels=CHANNELS,
                         image_size=IMG_SIZE,
                         patch_size=PATCH_SIZE,
                         embedding_dim=(PATCH_SIZE * PATCH_SIZE * CHANNELS))

print(patched)

# Why unsqueeze(0)?
# Add an extra batch dimension on the 0th index
patch_embedded_image = patched(sample.unsqueeze(0))

print(f"Image tensor shape:  \t\t{sample.shape}")
print(f"Input image shape: \t\t{sample.unsqueeze(0).shape} = [num_samples, "
      f"channels, hight, width]")
print(f"Output patch embedding shape: \t{patch_embedded_image.shape} = "
      f"[num_samples, number_of_patches, embedding_dimension]")


class MultiHeadAttention(nn.Module):
    """
    Multi-head Self-Attention Block (MSA) in ViT paper. Layer norm is applied
    before MSA block.
    parameters:
    -----------
    The values of parameters are referenced from Table 1 in the ViT paper.
    embedding_dim: Hidden size D
    num_heads: Number of heads in self-attention
    attn_dropout: dropout for training
    """
    def __init__(self, embedding_dim=768,
                 num_heads=12,
                 attn_dropout=0.0):
        super().__init__()

        # Norm (Layer Normalization, LN)
        self.norm = nn.LayerNorm(embedding_dim)

        # MSA block
        # batch_first=True, then the input and output tensors are provided as
        # (batch, seq, feature)
        self.multihead_attn = nn.MultiheadAttention(embedding_dim,
                                                    num_heads,
                                                    dropout=attn_dropout,
                                                    batch_first=True)

    # Forward pass
    # Set need_weights=False to use the optimized scaled_dot_product_attention
    # and achieve the best performance for MSA.
    def forward(self, x):
        x = self.norm(x)
        attn_output, _ = self.multihead_attn(query=x, key=x, value=x,
                                             need_weights=False)

        return attn_output

class MLP(nn.Module):
    """
    Multi-layer Perceptron network
    parameters:
    -----------
    embedding_dim: int, Hidden size D
    out_dim: int, MLP size from Table 1 in ViT paper
    """
    def __init__(self, embedding_dim: int = 768,
                 out_dim: int = 3072,
                 dropout: float = 0.1):
        super().__init__()
        # Apply Norm (Layer Normalization, LN) before MLP
        self.norm = nn.LayerNorm(embedding_dim)
        # Multi-layer perceptron (MLP)
        # "The MLP contains two layers with a GELU non-linearity."
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, out_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(out_dim, embedding_dim),
            nn.Dropout(p=dropout)
        )

    def forward(self, x):
        x = self.norm(x)
        x = self.mlp(x)
        return x

class TransformerEncoder_x1(nn.Module):
    """
    One Transformer Encoder block
    parameters:
    -----------
    """
    def __init__(self,
                 # MSA
                 embedding_dim: int = 768,
                 num_heads: int = 12,
                 attn_dropout: float = 0,
                 # MLP
                 mlp_out_dim: int = 3072,
                 mlp_dropout: float = 0.1):
        super().__init__()

        # 1. MSA block: Norm + Multi-Head Attention
        self.msa = MultiHeadAttention(embedding_dim=embedding_dim,
                                      num_heads=num_heads,
                                      attn_dropout=attn_dropout)
        # 2. MLP block: norm + MLP
        self.mlp = MLP(embedding_dim=embedding_dim,
                       out_dim=mlp_out_dim,
                       dropout=mlp_dropout)

    def forward(self, x):
        # 3. Residual connection for MSA block
        x = x + self.msa(x)
        # 4. Residual connection for MLP block
        x = x + self.mlp(x)
        return x

class ViT(nn.Module):
    """
    Vision Transformer
    parameters:
    -----------
    """
    def __init__(self,
                 # PatchEmbedding
                 channels: int = 3,
                 image_size: int = IMG_SIZE,
                 patch_size: int = 16,
                 embedding_dim: int = 768,
                 # TransformerEncoder
                 encoder_layers: int = 12,
                 # TransformerEncoder -- MSA
                 num_heads: int = 12,
                 attn_dropout: float = 0,
                 # TransformerEncoder -- MLP
                 mlp_out_dim: int = 3072,
                 mlp_dropout: float = 0.1,
                 # Output
                 num_classes: int = 1000,
                 embedding_dropout: float = 0.1):
        super().__init__()
        # Check image size is divisble
        assert (image_size % patch_size == 0), ("Image size should be an "
                                            "integer multiple of patch size.")
        # Find number of patches
        self.num_patches = (int(image_size // patch_size)) ** 2
        # Add learnable class embedding
        self.class_embedding = nn.Parameter(torch.randn(1, 1, embedding_dim),
                                            requires_grad=True)
        # Add position embeddin
        self.position_embedding = nn.Parameter(torch.randn(
            1, 1 + self.num_patches, embedding_dim), requires_grad=True)
        # Dropout for embedding
        self.embedding_dropout = nn.Dropout(embedding_dropout)
        # PatchEmbedding Block
        self.PatchEmbedding = PatchEmbedding(channels, image_size, patch_size,
                                             embedding_dim)
        # Transformer Encoder Block
        # Cascade L x TransformerEncoder_x1
        self.TransformerEncoder_xL = nn.Sequential(
            *[TransformerEncoder_x1(  # MSA
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                attn_dropout=attn_dropout,
                # MLP
                mlp_out_dim=mlp_out_dim,
                mlp_dropout=mlp_dropout) for _ in range(encoder_layers)])
        # MLP  classifier head
        self.classifier = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, num_classes))

    def forward(self, x):
        # input shape = [batch_size, channel, image_size, image_size]
        batch_size = x.shape[0]
        #  class_token
        class_token = self.class_embedding.expand(batch_size, -1, -1)
        x = self.PatchEmbedding(x)
        # Concatenates class_token (Equation 1)
        x = torch.cat((class_token, x), dim=1)
        # Add position embedding
        x = x + self.position_embedding
        # Embedding dropout
        x = self.embedding_dropout(x)
        # Pass embedding to TransformerEncoder
        x = self.TransformerEncoder_xL(x)
        # Put 0 index logit (Equation 4)
        x = self.classifier(x[:, 0])
        return x

# Create instance of ViT
print(f"Total number of classes: {len(classes)}")
vit = ViT(num_classes=len(classes))

# Use torchinfo to give a summary of the ViT model
# https://github.com/TylerYep/torchinfo

# Parameters:
# input_size = (color channels, iamge_height, image_width)
# batch_size = number of samples in a batch
# col_names = ["input_size", "output_size", "num_params", "params_percent",
#               "kernel_size", "mult_adds", "trainable"]
# col_width: width of each column
# row_settings: support ["ascii_only", "depth", "var_names"]

summary(model = vit,
        input_size = (BATCH_SIZE, CHANNELS, IMG_SIZE, IMG_SIZE),
        col_names = ["input_size", "output_size", "num_params", "trainable"],
        col_width = 20,
        row_settings = ["var_names"]
)

# Train 1 epoch
def train_1Epoch(device: torch.device,
                 model: nn.Module,
                 dataloader: torch.utils.data.DataLoader,
                 loss_fn: nn.Module,
                 optimizer: nn.Module):
    """
    Train a model in an epoch.
    dataloader: train_dataloader
    Returns:
    (epoch_loss, epoch_accuracy): tuple of float type
    """
    # Setup model to training mode
    model.train()  # training mode
    phase = "Train"
    running_loss, running_correct = 0.0, 0
    completed_samples = 0

    # Load dataloader, and traverse each batch
    for batch_id, data in enumerate(dataloader):
        X = data[0].to(device)
        y = data[1].to(device)  # ground truth label
        optimizer.zero_grad()  # zero the parameter gradients
        # forward propagation
        y_predict = model(X)
        loss = loss_fn(y_predict, y)
        # backward propagation only when training mode
        loss.backward()
        optimizer.step()  # update weights & bias
        #  statistics for each batch
        running_loss += loss.item()
        # compute accuracy
        y_predict_label = torch.argmax(y_predict, dim=1)
        running_correct += torch.eq(y, y_predict_label).sum().item()
        # logging for completed batch
        # completed_samples += len(X)
        # print(f"{phase}ed: {completed_samples}/{len(dataloader.dataset)} samples")

    # Compute average loss and accuracy ** per batch **
    # len(dataloader.dataset) = number of samples
    # len(dataloader) = number of batches
    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = running_correct / len(dataloader.dataset)
    # print(f"\t{phase}: loss = {running_loss} / {len(dataloader)}")
    # print(f"\t{phase}: accu = {running_correct} / {len(dataloader.dataset)}")
    return epoch_loss, epoch_accuracy

# Evaluate 1 epoch for validation/test
def eval_1Epoch(device: torch.device,
                model: nn.Module,
                dataloader: torch.utils.data.DataLoader,
                loss_fn: nn.Module):
    """
    Evaluate a model for one epoch on validation/test data.
    Returns:
        (epoch_loss, epoch_accuracy): tuple of float
    """
    model.eval()
    running_loss, running_correct = 0.0, 0

    with torch.inference_mode():
        for batch_id, data in enumerate(dataloader):
            X = data[0].to(device)
            y = data[1].to(device)

            y_predict = model(X)
            loss = loss_fn(y_predict, y)

            running_loss += loss.item()
            y_predict_label = torch.argmax(y_predict, dim=1)
            running_correct += torch.eq(y, y_predict_label).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = running_correct / len(dataloader.dataset)
    return epoch_loss, epoch_accuracy

def trainAll(device: torch.device,
             model: nn.Module,
             train_dataloader: torch.utils.data.DataLoader,
             eval_dataloader: torch.utils.data.DataLoader,
             loss_fn: nn.Module,
             optimizer: nn.Module,
             epochs: int,
             extra_config=None):
    """
    """
    start_train = time.time()
    results = {"train_loss": [],
               "train_accuracy": [],
               "val_loss": [],
               "val_accuracy": [],
               "best_val_accuracy": 0.0,
               "best_epoch": -1,
               "checkpoint_path": str(CHECKPOINT_PATH),
               "time_spent_min": 0.0}
    # use the designated device
    model.to(device)
    print(f"Starting training on {device} device.")
    best_val_accuracy = 0.0
    save_run_config(extra=extra_config)
    # train multiple epoches
    for epo in tqdm(range(epochs)):
        print(f"\nEpoch {epo + 1}/{epochs} - train start")
        train_loss, train_accuracy = train_1Epoch(device=device,
                                                  model=model,
                                                  dataloader=train_dataloader,
                                                  loss_fn=loss_fn,
                                                  optimizer=optimizer)
        print(f"Epoch {epo + 1}/{epochs} - validation start")
        val_loss, val_accuracy = eval_1Epoch(device=device,
                                             model=model,
                                             dataloader=eval_dataloader,
                                             loss_fn=loss_fn)
        results["train_loss"].append(train_loss)
        results["train_accuracy"].append(train_accuracy)
        results["val_loss"].append(val_loss)
        results["val_accuracy"].append(val_accuracy)

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            results["best_val_accuracy"] = val_accuracy
            results["best_epoch"] = epo + 1
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epo,
                "best_val_acc": best_val_accuracy,
                "imsize": IMG_SIZE,
                "patchsize": PATCH_SIZE,
                "classes": classes,
                "run_name": RUN_NAME,
                "run_tag": RUN_TAG,
            }, CHECKPOINT_PATH)
            print(f"Saved new best checkpoint: val_acc={best_val_accuracy:.4f}")

        print(f"Epoch: {1 + epo}/{epochs}, training: loss = {train_loss:.4f} "
              f"\t accuracy = {train_accuracy:.3%}")
        print(f"Epoch: {1 + epo}/{epochs}, validation: loss = {val_loss:.4f} "
              f"\t accuracy = {val_accuracy:.3%}")

    end_train = time.time()
    time_spent = (end_train - start_train) / 60
    results["time_spent_min"] = time_spent
    print(f"Time spent: {time_spent:.2f} minutes")
    with open(SUMMARY_PATH, "w") as f:
        json.dump(results, f, indent=4)
    return results

def randomSeed(seed_number: int):
    """
    Setup random seeds for reproducibility
    """
    torch.manual_seed(seed_number)
    # random seed for CUDA if CUDA is available
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_number)

# ---------------------------------------------------------------------
# Optional custom ViT training from scratch
# Comment out to skip training the non-pretrained ViT model.
# ---------------------------------------------------------------------
# optimizer_Adam = torch.optim.Adam(params=vit.parameters(),
#                                   # Base LR from Table 3 for ViT-* ImageNet-1k
#                                   lr=3e-3,
#                                   betas=(0.9, 0.999),
#                                   # default values but also mentioned in ViT paper
#                                   # section 4.1 (Training & Fine-tuning)
# # from the ViT paper section 4.1 (Training & Fine-tuning) and Table 3 for ViT-*
#                                   # ImageNet-1k
#                                   weight_decay=0.3)
# optimizer_SGD = torch.optim.SGD(params=vit.parameters(),
#                                 lr=3e-3,
#                                 momentum=0.2,
#                                 weight_decay=0.3)
# optimizer_selected = optimizer_SGD

# ---------------------------------------------------------------------
# Un-comment above to keep non-pretrained ViT model
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# KEEP DEFINITION FOR LOSS_FN
# Setup the loss function for multi-class classification
loss_fn = torch.nn.CrossEntropyLoss()
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# Comment out to skip training the non-pretrained ViT model.
# ---------------------------------------------------------------------

# # Setup a random seed
# randomSeed(SEED_NO)
# # Train the model and save the training results to a dictionary
# results = trainAll(device=device,
#                    model=vit,
#                    train_dataloader=train_dataloader,
#                    eval_dataloader=val_dataloader,
#                    loss_fn=loss_fn,
#                    optimizer=optimizer_selected,
#                    epochs=NUM_EPOCH)
#
# ---------------------------------------------------------------------
# Un-comment above to keep non-pretrained ViT model
# ---------------------------------------------------------------------

def plotComparison(list1: list(), label1: str,
                   list2: list(), label2: str,
                   title: str,
                   y_label: str, save_name):
    steps = len(list1)
    x = np.linspace(1, steps, num=steps, endpoint=True)
    # plot setup
    # plt.style.use("seaborn-dark")
    fig, ax = plt.subplots(dpi=100)
    line1, = ax.plot(x, list1)
    line2, = ax.plot(x, list2)
    ax.set_xlabel("Epoch", fontweight='bold')
    ax.set_ylabel(y_label, fontweight='bold')
    ax.set_title(title, fontweight='bold')
    ax.legend(handles=[line1, line2], labels=[label1, label2], loc='best')
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / save_name, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def append_experiment_log(row_dict):
    file_exists = EXPERIMENT_LOG_PATH.exists()

    with open(EXPERIMENT_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)

# ---------------------------------------------------------------------
# Comment out to skip training the non-pretrained ViT model.
# ---------------------------------------------------------------------
# plotComparison(results["train_loss"], "Train Loss",
#                results["val_loss"], "Validation Loss",
#                "Loss Per Epoch",
#                "Loss", "loss_curve.png")
#
# plotComparison(results["train_accuracy"], "Train Accuracy",
#                results["val_accuracy"], "Validation Accuracy",
#                "Accuracy Per Epoch",
#                "Accuracy", accuracy_curve.png"")
#
# test_loss, test_accuracy = eval_1Epoch(device=device,
#                                        model=vit,
#                                        dataloader=test_dataloader,
#                                        loss_fn=loss_fn)
#
# print(f"Accuracy on test data: {test_accuracy:.3%}")
#
# # Records of the test accuracy with SEED_NO
# test_acc_dict = {}
# test_acc_dict[SEED_NO] = test_accuracy
# print(test_acc_dict)

# ---------------------------------------------------------------------
# Un-comment above to keep non-pretrained ViT model
# ---------------------------------------------------------------------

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
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", bbox_inches="tight")
    plt.show()
    plt.close(fig)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    with open(RUN_DIR / "classification_report.txt", "w") as f:
        f.write(report)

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
        "patch_size": PATCH_SIZE,
        "channels": CHANNELS,
        "dataset_dir": str(dataset_dir),
        "classes": classes,
        "train_size": len(train_data),
        "val_size": len(val_data),
        "test_size": len(test_data),
    }

    if extra is not None:
        config.update(extra)

    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)

def predictImage(model: nn.Module,
                 image_path: str,
                 label_list: list,
                 transform=None,
                 device: torch.device = device):
    """
    model = vit
    image = "path/file.jpg"
    transform = the same transform as the trainging data
    """
    image = torchvision.io.read_image(str(image_path))
    # output (Tensor[image_channels, image_height, image_width])
    image = image.type(torch.float32)
    image = image / 255.0  # normalized to [0,1]

    if transform:
        image = transform(image)

    # Start prediction using inference_mode()
    model.to(device)
    model.eval()
    with torch.inference_mode():
        # Add 1 dimension to become [num_samples, channel, image_size, image_size]
        img_tensor = image.unsqueeze(dim=0)
        pred_logit = model(img_tensor.to(device))

        # Convert logits to probability distribution
        pred_prob = torch.softmax(pred_logit, dim=1)
        max_prob = pred_prob.max()

        # Convert probability to label
        pred_id = torch.argmax(pred_prob, dim=1)
        label_str = label_list[pred_id]

        print("Prediction probability for each class:", pred_prob)

    # plot the image
    # need to convert image back to HWC
    plt_img = image.permute(1, 2, 0)
    plt.imshow(plt_img)
    title = f"Prediction: {label_str}\n probility = {max_prob:.2%}"
    plt.title(title)
    plt.axis(False)
    plt.show()

root_dir = Path(dataset_dir)

non_ai_dir = root_dir / "NON_AI_GENERATED"
ai_gen_dir = root_dir / "AI_GENERATED"

image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_random_image(folder):
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in image_exts])
    if not files:
        raise ValueError(f"No image files found in {folder}")
    return str(random.choice(files))

filename1 = get_random_image(non_ai_dir)
filename2 = get_random_image(ai_gen_dir)

random_image = [filename1, filename2]

# Make prediction
if RUN_DEBUG_PREDICTIONS:
    for image in random_image:
        predictImage(model=vit,
                     image_path=image,
                     label_list=classes,
                     transform=transform_original,
                     device=device)


# ---------------------------------------------------------------------------
# Pre-Trained Model
# ---------------------------------------------------------------------------

# Get the pretrained weights for the Vision Transformer - base
pretrained_weights = torchvision.models.ViT_B_16_Weights.DEFAULT

# Setup the ViT model with the specified pretrained weights
pretrained_vit = torchvision.models.vit_b_16(weights=pretrained_weights).to(device)

# Freeze the parameters
for param in pretrained_vit.parameters():
    param.requires_grad = False

# Replace classifier head
pretrained_vit.heads = nn.Linear(in_features=768, out_features=len(classes)).to(device)

# Unfreeze final 2 encoder blocks
for param in pretrained_vit.encoder.layers[-2:].parameters():
    param.requires_grad = True

# Unfreeze final layer norm
for param in pretrained_vit.encoder.ln.parameters():
    param.requires_grad = True

# Use torchinfo to print the summary of the model
summary(model = pretrained_vit,
        input_size = (BATCH_SIZE, CHANNELS, IMG_SIZE, IMG_SIZE),
        col_names = ["input_size", "output_size", "num_params", "trainable"],
        col_width = 20,
        row_settings = ["var_names"]
)

# The dataset need to use the same transform in the pretrained ViT model
# Clean transform for validation/test
eval_transform_pViT = pretrained_weights.transforms()
print(eval_transform_pViT)

# Stronger augmentation for training
train_transform_pViT = v2.Compose([
    v2.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0), antialias=True),
    v2.RandomHorizontalFlip(p=0.5),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406],
                 std=[0.229, 0.224, 0.225]),
])

# Base dataset with no transform yet
dataset_pViT_base = torchvision.datasets.ImageFolder(dataset_dir, transform=None)
print("The original content of AI & Non-AI Dataset")
print(f"Number of images: {len(dataset_pViT_base)}")
print(f"Number of classes: {len(dataset_pViT_base.classes)}")

# Split base dataset first
train_subset_pViT, val_subset_pViT, test_subset_pViT = torch.utils.data.random_split(
    dataset_pViT_base, split_ratio
)

class TransformedSubset(torch.utils.data.Dataset):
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

# Apply different transforms to each split
train_data_pViT = TransformedSubset(train_subset_pViT, transform=train_transform_pViT)
val_data_pViT = TransformedSubset(val_subset_pViT, transform=eval_transform_pViT)
test_data_pViT = TransformedSubset(test_subset_pViT, transform=eval_transform_pViT)

# Create dataloaders
train_dataloader_pViT = torch.utils.data.DataLoader(train_data_pViT,
                              batch_size=BATCH_SIZE,
                              shuffle=True,
                              num_workers=NUM_WORKERS)

val_dataloader_pViT = torch.utils.data.DataLoader(val_data_pViT,
                              batch_size=BATCH_SIZE,
                              shuffle=False,
                              num_workers=NUM_WORKERS)

test_dataloader_pViT = torch.utils.data.DataLoader(test_data_pViT,
                              batch_size=BATCH_SIZE,
                              shuffle=False,
                              num_workers=NUM_WORKERS)

print("For the pretrained ViT,")
print("\tSize of training data: ", len(train_data_pViT))
print("\tSize of validation data: ", len(val_data_pViT))
print("\tSize of test data: ", len(test_data_pViT))

optimizer_Adam_pViT = torch.optim.Adam(
    params=filter(lambda p: p.requires_grad, pretrained_vit.parameters()),
    lr=1e-4,
    betas=(0.9, 0.999),
    weight_decay=0.01
)

optimizer_pViT = optimizer_Adam_pViT

randomSeed(SEED_NO)

if RUN_TRAINING:
    pretrained_vit_results = trainAll(device=device,
                                  model=pretrained_vit,
                                  train_dataloader=train_dataloader_pViT,
                                  eval_dataloader=val_dataloader_pViT,
                                  loss_fn=loss_fn,
                                  optimizer=optimizer_pViT,  # !!!
                                  epochs=NUM_EPOCH)

    plotComparison(pretrained_vit_results["train_loss"], "Train Loss",
               pretrained_vit_results["val_loss"], "Validation Loss",
               "Loss Per Epoch", "Loss", "loss_curve.png")

    plotComparison(pretrained_vit_results["train_accuracy"], "Train Accuracy",
               pretrained_vit_results["val_accuracy"], "Validation Accuracy",
               "Accuracy Per Epoch",
               "Accuracy", "accuracy_curve.png")

### Load the best checkpoint before testing
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    pretrained_vit.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded best checkpoint from epoch {checkpoint['epoch'] + 1} "
      f"with val_acc={checkpoint['best_val_acc']:.4f}")

### Find accuracy on the test data
    test_loss_pViT, test_accuracy_pViT = eval_1Epoch(device=device,
                                                 model=pretrained_vit,
                                                 dataloader=test_dataloader_pViT,
                                                 loss_fn=loss_fn)

    print(f"Accuracy on test data: {test_accuracy_pViT:.3%}")

    save_confusion_outputs(pretrained_vit, test_dataloader_pViT, device, classes)

    append_experiment_log({
    "run_name": RUN_NAME,
    "run_tag": RUN_TAG,
    "model_type": "pretrained_vit_partial_finetune",
    "seed": SEED_NO,
    "epochs": NUM_EPOCH,
    "batch_size": BATCH_SIZE,
    "img_size": IMG_SIZE,
    "patch_size": PATCH_SIZE,
    "optimizer": type(optimizer_pViT).__name__,
    "learning_rate": optimizer_pViT.param_groups[0]["lr"],
    "train_acc_last": pretrained_vit_results["train_accuracy"][-1],
    "val_acc_last": pretrained_vit_results["val_accuracy"][-1],
    "best_val_acc": pretrained_vit_results["best_val_accuracy"],
    "best_epoch": pretrained_vit_results["best_epoch"],
    "test_acc": test_accuracy_pViT,
    "runtime_min": pretrained_vit_results["time_spent_min"],
    "checkpoint_path": str(CHECKPOINT_PATH),
    "notes": "pretrained transfer, head + last 2 encoder blocks + final layer norm"
    })

# Make prediction
if RUN_DEBUG_PREDICTIONS:
    for image in random_image:
        predictImage(model=pretrained_vit,
                     image_path=image,
                     label_list=classes,
                     transform=eval_transform_pViT,
                     device=device)

save_run_config()

