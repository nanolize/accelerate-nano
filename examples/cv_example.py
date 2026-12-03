# Copyright 2021 The HuggingFace Inc. team. Licensed under the Apache License, Version 2.0.
# Expects a folder of `{label}_{number}.jpg` images; complete_cv_example.py imports the helpers below.
import argparse
import os
import re

import numpy as np
import PIL
import torch
from timm import create_model
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, RandomResizedCrop, Resize, ToTensor

from accelerate import Accelerator
from accelerate.utils import set_seed


def extract_label(fname):
    stem = fname.split(os.path.sep)[-1]
    return re.search(r"^(.*)_\d+\.jpg$", stem).groups()[0]


class PetsDataset(Dataset):
    def __init__(self, file_names, image_transform=None, label_to_id=None):
        self.file_names = file_names
        self.image_transform = image_transform
        self.label_to_id = label_to_id

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        fname = self.file_names[idx]
        image = PIL.Image.open(fname).convert("RGB")
        if self.image_transform is not None:
            image = self.image_transform(image)
        label = extract_label(fname)
        if self.label_to_id is not None:
            label = self.label_to_id[label]
        return {"image": image, "label": label}


def list_images(data_dir):
    """Returns the image paths and the label -> class index mapping."""
    file_names = [os.path.join(data_dir, fname) for fname in os.listdir(data_dir) if fname.endswith(".jpg")]
    labels = sorted({extract_label(fname) for fname in file_names})
    return file_names, {label: i for i, label in enumerate(labels)}


def prepare_training(accelerator, config, file_names, label_to_id):
    """
    Splits the images 80/20 with numpy's global RNG (seed it first) and returns the prepared
    (model, optimizer, train_dataloader, eval_dataloader, lr_scheduler) and the input normalization function.
    """
    image_size = config["image_size"]
    if not isinstance(image_size, (list, tuple)):
        image_size = (image_size, image_size)
    batch_size = int(config["batch_size"])

    random_perm = np.random.permutation(len(file_names))
    cut = int(0.8 * len(file_names))
    train_dataset = PetsDataset(
        [file_names[i] for i in random_perm[:cut]],
        image_transform=Compose([RandomResizedCrop(image_size, scale=(0.5, 1.0)), ToTensor()]),
        label_to_id=label_to_id,
    )
    eval_dataset = PetsDataset(
        [file_names[i] for i in random_perm[cut:]],
        image_transform=Compose([Resize(image_size), ToTensor()]),
        label_to_id=label_to_id,
    )
    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=4)
    eval_dataloader = DataLoader(eval_dataset, shuffle=False, batch_size=batch_size, num_workers=4)

    model = create_model("resnet50d", pretrained=True, num_classes=len(label_to_id))
    # Must precede the optimizer creation on TPU.
    model = model.to(accelerator.device)

    # Only the classifier is trained.
    for param in model.parameters():
        param.requires_grad = False
    for param in model.get_classifier().parameters():
        param.requires_grad = True

    mean = torch.tensor(model.default_cfg["mean"])[None, :, None, None].to(accelerator.device)
    std = torch.tensor(model.default_cfg["std"])[None, :, None, None].to(accelerator.device)

    lr = config["lr"]
    optimizer = torch.optim.Adam(params=model.parameters(), lr=lr / 25)
    lr_scheduler = OneCycleLR(
        optimizer=optimizer, max_lr=lr, epochs=int(config["num_epochs"]), steps_per_epoch=len(train_dataloader)
    )
    return *accelerator.prepare(model, optimizer, train_dataloader, eval_dataloader, lr_scheduler), (
        lambda images: (images - mean) / std
    )


def train_step(accelerator, model, optimizer, lr_scheduler, normalize, batch):
    batch = {k: v.to(accelerator.device) for k, v in batch.items()}
    loss = torch.nn.functional.cross_entropy(model(normalize(batch["image"])), batch["label"])
    accelerator.backward(loss)
    optimizer.step()
    lr_scheduler.step()
    optimizer.zero_grad()
    return loss


def evaluate_epoch(accelerator, model, eval_dataloader, normalize, epoch):
    """Prints and returns the accuracy, between 0 and 1."""
    model.eval()
    accurate = 0
    num_elems = 0
    for batch in eval_dataloader:
        batch = {k: v.to(accelerator.device) for k, v in batch.items()}
        with torch.no_grad():
            outputs = model(normalize(batch["image"]))
        predictions, references = accelerator.gather_for_metrics((outputs.argmax(dim=-1), batch["label"]))
        accurate_preds = predictions == references
        num_elems += accurate_preds.shape[0]
        accurate += accurate_preds.long().sum()

    eval_metric = accurate.item() / num_elems
    accelerator.print(f"epoch {epoch}: {100 * eval_metric:.2f}")
    return eval_metric


def training_function(config, args):
    accelerator = Accelerator(cpu=args.cpu, mixed_precision=args.mixed_precision)
    file_names, label_to_id = list_images(args.data_dir)
    set_seed(int(config["seed"]))
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler, normalize = prepare_training(
        accelerator, config, file_names, label_to_id
    )

    for epoch in range(int(config["num_epochs"])):
        model.train()
        for batch in train_dataloader:
            train_step(accelerator, model, optimizer, lr_scheduler, normalize, batch)
        evaluate_epoch(accelerator, model, eval_dataloader, normalize, epoch)
    accelerator.end_training()


def main():
    parser = argparse.ArgumentParser(description="Simple example of training script.")
    parser.add_argument("--data_dir", required=True, help="The data folder on disk.")
    parser.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        help="Whether to use mixed precision. Choosebetween fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10.and an Nvidia Ampere GPU.",
    )
    parser.add_argument("--cpu", action="store_true", help="If passed, will train on the CPU.")
    args = parser.parse_args()
    config = {"lr": 3e-2, "num_epochs": 3, "seed": 42, "batch_size": 64, "image_size": 224}
    training_function(config, args)


if __name__ == "__main__":
    main()
