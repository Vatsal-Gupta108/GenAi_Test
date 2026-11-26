"""Train the 3-fold DefectNet (U-Net + EfficientNet-B3, 2x input) models.

Run on Kaggle with GPU:  python src/train.py 0 1 2
"""
import sys
from utils import *

TRAIN_MODELS = False
TRAIN_FOLDS = False
SMALL_TEST = False
FOLDS = [0, 1, 2]
EPOCHS_A = 20
EPOCHS_B = 22
WANDB_PROJECT = '23f3002118-t32026'
USE_WANDB = True
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
print('device:', device)
if SMALL_TEST:
    EPOCHS_A = 1
    EPOCHS_B = 1
    FOLDS = [0]
os.makedirs('/kaggle/working/weights', exist_ok=True)
if USE_WANDB:
    try:
        import wandb
        from kaggle_secrets import UserSecretsClient

        wandb.login(
            key=UserSecretsClient().get_secret(
                'WANDB_API_KEY'
            )
        )
    except Exception as error:
        print('wandb did not start:', error)
        USE_WANDB = False

TRAIN_FOLDS = True
if len(sys.argv) > 1:
    FOLDS = []
    for value in sys.argv[1:]:
        FOLDS.append(int(value))


csv_files = glob.glob(
    '/kaggle/input/**/*.csv', recursive=True
)

train_csv = ''

sample_csv = ''

for file_name in csv_files:
    short_name = os.path.basename(file_name).lower()
    if 'train' in short_name:
        train_csv = file_name
    if 'sample' in short_name:
        sample_csv = file_name

path_of = {}

for path in glob.glob(
    '/kaggle/input/**/*.jpg', recursive=True
):
    image_name = os.path.basename(path)[:-4]
    path_of[image_name] = path

train_df = pd.read_csv(train_csv).fillna('')

table = train_df.pivot(
    index='image_id',
    columns='defect_type',
    values='mask_rle',
)

table = table[CLASSES].fillna('')

image_ids = list(table.index)

rles = table.values

test_ids = list(
    pd.read_csv(sample_csv)['image_id'].unique()
)

if SMALL_TEST:
    image_ids = image_ids[:400]
    rles = rles[:400]
    test_ids = test_ids[:64]

def read_images(ids):
    all_images = np.zeros(
        (len(ids), HEIGHT, WIDTH), dtype=np.uint8
    )
    for position in range(len(ids)):
        all_images[position] = cv2.imread(
            path_of[ids[position]], 0
        )
    return all_images

train_images = read_images(image_ids)

test_images = read_images(test_ids)

print(train_images.shape, test_images.shape)

presence_list = []

for row in rles:
    row_flags = []
    for rle_text in row:
        row_flags.append(len(str(rle_text).strip()) > 0)
    presence_list.append(row_flags)

presence = np.array(presence_list)

print('images with each defect:', presence.sum(axis=0))


pattern_all = []

for row in presence:
    text = ''
    for flag in row:
        if flag:
            text = text + '1'
        else:
            text = text + '0'
    pattern_all.append(text)

splits = list(
    StratifiedKFold(5, shuffle=True, random_state=42).split(
        image_ids, pattern_all
    )
)

for part in range(5):
    print(
        'part',
        part,
        'has',
        len(splits[part][1]),
        'validation images',
    )


THRESHOLDS = [0.2, 0.3, 0.4, 0.5]

def average_prediction(models, images):
    probabilities = 0
    label_probabilities = 0
    for one_model in models:
        pixel_probs, label_probs = predict(
            one_model, images
        )
        probabilities = probabilities + pixel_probs / len(
            models
        )
        label_probabilities = (
            label_probabilities + label_probs / len(models)
        )
    return probabilities, label_probabilities

def get_stats(models, indices):
    loader = DataLoader(
        DefectDataset(indices, train_images, rles),
        batch_size=8,
        shuffle=False,
        num_workers=2,
    )
    overlap = {}
    area = {}
    for t in THRESHOLDS:
        overlap[t] = []
        area[t] = []
    true_area = []
    label_prob = []
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        probabilities, labels = average_prediction(
            models, images
        )
        true_area.append(
            masks.sum(dim=(2, 3)).cpu().numpy()
        )
        label_prob.append(labels.cpu().numpy())
        for t in THRESHOLDS:
            predicted = (probabilities > t).float()
            overlap[t].append(
                (predicted * masks)
                .sum(dim=(2, 3))
                .cpu()
                .numpy()
            )
            area[t].append(
                predicted.sum(dim=(2, 3)).cpu().numpy()
            )
    for t in THRESHOLDS:
        overlap[t] = np.concatenate(overlap[t])
        area[t] = np.concatenate(area[t])
    return (
        overlap,
        area,
        np.concatenate(true_area),
        np.concatenate(label_prob),
    )

def quick_score(model, indices):
    overlap, area, true_area, label_prob = get_stats(
        [model], indices
    )
    predicted = area[0.5] >= 100
    has_defect = true_area > 0
    dice = np.where(
        predicted,
        2 * overlap[0.5] / (area[0.5] + true_area + 1e-9),
        0,
    )
    mean_dice = dice[has_defect].mean()
    false_rate = (predicted & ~has_defect).sum() / (
        ~has_defect
    ).sum()
    return (
        0.7 * mean_dice + 0.3 * (1 - false_rate),
        mean_dice,
    )


def make_fold_loader(train_idx_fold):
    extra_weight = np.array([1.0, 3.0, 0.0, 0.5])
    weights = 1 + (
        presence[train_idx_fold] * extra_weight
    ).sum(axis=1)
    sampler = WeightedRandomSampler(
        torch.tensor(weights, dtype=torch.double),
        num_samples=len(train_idx_fold),
        replacement=True,
    )
    dataset = DefectDataset(
        train_idx_fold, train_images, rles, augment=True
    )
    return DataLoader(
        dataset,
        batch_size=8,
        sampler=sampler,
        drop_last=True,
        num_workers=2,
    )

smp_dice_loss = smp.losses.DiceLoss(
    'multilabel', from_logits=True
)

def train_one_epoch_b(
    model, loader, optimizer, scheduler, scaler
):
    model.train()
    total_loss = 0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        with torch.autocast('cuda'):
            out_masks, out_labels = model(images)
        out_masks = out_masks.float()
        out_labels = out_labels.float()
        has_defect = (masks.sum(dim=(2, 3)) > 0).float()
        loss = (
            0.5 * bce_loss(out_masks, masks)
            + 0.5 * smp_dice_loss(out_masks, masks)
            + 0.2 * bce_loss(out_labels, has_defect)
        )
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss = total_loss + loss.item()
    return total_loss / len(loader)

def train_one_fold(fold):
    train_idx_fold = splits[fold][0]
    val_idx_fold = splits[fold][1]
    loader = make_fold_loader(train_idx_fold)
    model = DefectNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2e-4, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=2e-4,
        total_steps=EPOCHS_B * len(loader),
    )
    scaler = torch.amp.GradScaler('cuda')
    best_score = -1
    for epoch in range(EPOCHS_B):
        loss_now = train_one_epoch_b(
            model, loader, optimizer, scheduler, scaler
        )
        model.eval()
        score, dice = quick_score(model, val_idx_fold)
        print(
            'fold',
            fold,
            'epoch',
            epoch + 1,
            '/',
            EPOCHS_B,
            '| loss',
            round(loss_now, 4),
            '| val score',
            round(score, 4),
        )
        if score > best_score:
            best_score = score
            torch.save(
                model.state_dict(),
                '/kaggle/working/weights/Unet_tu-efficientnet_b3_x2_f'
                + str(fold)
                + '.pth',
            )
    return best_score

if TRAIN_FOLDS:
    for fold in FOLDS:
        print(
            'best val score of fold',
            fold,
            ':',
            train_one_fold(fold),
        )
