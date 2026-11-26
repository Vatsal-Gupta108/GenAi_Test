"""Shared helpers for SurfaceGuard AI: RLE masks, dataset, models and loss."""

import os, glob, random, time
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
)
import segmentation_models_pytorch as smp

HEIGHT = 128


WIDTH = 800


CLASSES = ['defect_a', 'defect_b', 'defect_c', 'defect_d']


device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)


def rle_to_mask(rle, h=HEIGHT, w=WIDTH):
    flat = np.zeros(h * w, dtype=np.uint8)
    numbers = str(rle).split()
    for k in range(0, len(numbers), 2):
        start = int(numbers[k]) - 1
        length = int(numbers[k + 1])
        flat[start : start + length] = 1
    return flat.reshape((h, w), order='F')


def mask_to_rle(mask):
    flat = mask.flatten(order='F')
    pixels = np.concatenate([[0], flat, [0]])
    changes = np.where(pixels[1:] != pixels[:-1])[0] + 1
    changes[1::2] = changes[1::2] - changes[::2]
    if len(changes) == 0:
        return ' '
    text = ''
    for number in changes:
        text = text + str(number) + ' '
    return text.strip()


def make_mask_picture(rles_of_one_image):
    mask = np.zeros((HEIGHT, WIDTH, 4), dtype=np.float32)
    for c in range(4):
        mask[:, :, c] = rle_to_mask(rles_of_one_image[c])
    return mask


def random_flip_and_brightness(image, mask):
    if random.random() < 0.5:
        image = image[:, ::-1]
        mask = mask[:, ::-1, :]
    if random.random() < 0.5:
        image = image[::-1, :]
        mask = mask[::-1, :, :]
    factor = random.uniform(0.8, 1.2)
    image = np.clip(image * factor, 0, 1)
    return image, mask


class DefectDataset(Dataset):
    def __init__(
        self, indices, images, rles=None, augment=False
    ):
        self.indices = indices
        self.images = images
        self.rles = rles
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        image = self.images[j].astype(np.float32) / 255.0
        mask = np.zeros(
            (HEIGHT, WIDTH, 4), dtype=np.float32
        )
        if self.rles is not None:
            mask = make_mask_picture(self.rles[j])
        if self.augment:
            image, mask = random_flip_and_brightness(
                image, mask
            )
        image = torch.tensor(
            image.copy(), dtype=torch.float32
        ).unsqueeze(0)
        mask = torch.tensor(
            mask.copy(), dtype=torch.float32
        ).permute(2, 0, 1)
        return image, mask


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x)


class MyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.d1 = DoubleConv(1, 32)
        self.d2 = DoubleConv(32, 64)
        self.d3 = DoubleConv(64, 128)
        self.d4 = DoubleConv(128, 256)
        self.bottom = DoubleConv(256, 512)
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.u4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.u3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.u2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.u1 = DoubleConv(64, 32)
        self.out = nn.Conv2d(32, 4, 1)

    def forward(self, x):
        x = (x - 0.45) / 0.225
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        c4 = self.d4(self.pool(c3))
        b = self.bottom(self.pool(c4))
        x = self.u4(torch.cat([self.up4(b), c4], dim=1))
        x = self.u3(torch.cat([self.up3(x), c3], dim=1))
        x = self.u2(torch.cat([self.up2(x), c2], dim=1))
        x = self.u1(torch.cat([self.up1(x), c1], dim=1))
        return self.out(x)


bce_loss = nn.BCEWithLogitsLoss()


def dice_loss(logits, masks):
    probabilities = torch.sigmoid(logits)
    overlap = (probabilities * masks).sum(dim=(2, 3))
    total = probabilities.sum(dim=(2, 3)) + masks.sum(
        dim=(2, 3)
    )
    return 1 - ((2 * overlap + 1) / (total + 1)).mean()


class BigGray(nn.Module):
    def __init__(self, net, scale=2):
        super().__init__()
        self.net = net
        self.scale = scale

    def forward(self, x):
        x = (x - 0.45) / 0.225
        x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(
            x,
            scale_factor=self.scale,
            mode='bilinear',
            align_corners=False,
        )
        out = self.net(x)
        return F.interpolate(
            out,
            size=(HEIGHT, WIDTH),
            mode='bilinear',
            align_corners=False,
        )


class DefectNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            weights_name = 'imagenet'
        else:
            weights_name = None
        self.base = smp.Unet(
            'tu-efficientnet_b3',
            encoder_weights=weights_name,
            in_channels=3,
            classes=4,
            aux_params={'classes': 4, 'dropout': 0.2},
        )
        self.register_buffer(
            'mean',
            torch.tensor([0.485, 0.456, 0.406]).view(
                1, 3, 1, 1
            ),
        )
        self.register_buffer(
            'std',
            torch.tensor([0.229, 0.224, 0.225]).view(
                1, 3, 1, 1
            ),
        )

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(
            x,
            scale_factor=2,
            mode='bilinear',
            align_corners=False,
        )
        x = (x - self.mean) / self.std
        masks, labels = self.base(x)
        masks = F.interpolate(
            masks,
            size=(HEIGHT, WIDTH),
            mode='bilinear',
            align_corners=False,
        )
        return masks, labels


def predict(model, images):
    with torch.no_grad():
        with torch.autocast('cuda'):
            masks, labels = model(images)
    return torch.sigmoid(masks.float()), torch.sigmoid(
        labels.float()
    )
