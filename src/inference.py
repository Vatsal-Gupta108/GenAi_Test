"""Load the trained fold models, tune post-processing on validation data and write submission.csv.

Run on Kaggle with GPU:  python src/inference.py
"""
from utils import *

TRAIN_MODELS = False
TRAIN_FOLDS = False
SMALL_TEST = False
FOLDS = [0, 1, 2]
EPOCHS_A = 20
EPOCHS_B = 22
WANDB_PROJECT = '23f3002118-t32026'
USE_WANDB = False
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


models = {}

for fold in FOLDS:
    file_name = (
        'Unet_tu-efficientnet_b3_x2_f' + str(fold) + '.pth'
    )
    found = glob.glob(
        '/kaggle/**/' + file_name, recursive=True
    )
    assert len(found) > 0, (
        file_name
        + ' not found - attach the output of my 3-fold notebook'
    )
    model = DefectNet(pretrained=False)
    model.load_state_dict(
        torch.load(found[0], map_location=device)
    )
    models[fold] = model.to(device).eval()

print('loaded models for folds:', list(models.keys()))


all_overlap = {}

all_area = {}

for t in THRESHOLDS:
    all_overlap[t] = []
    all_area[t] = []

all_true = []

all_label = []

pair_image = []

pair_fold = []

for fold in FOLDS:
    val_idx_fold = splits[fold][1]
    fold_overlap, fold_area, fold_true, fold_label = (
        get_stats([models[fold]], val_idx_fold)
    )
    for t in THRESHOLDS:
        all_overlap[t].append(fold_overlap[t])
        all_area[t].append(fold_area[t])
    all_true.append(fold_true)
    all_label.append(fold_label)
    pair_image.append(val_idx_fold)
    for image_number in val_idx_fold:
        pair_fold.append(fold)

overlap = {}

area = {}

for t in THRESHOLDS:
    overlap[t] = np.concatenate(all_overlap[t])
    area[t] = np.concatenate(all_area[t])

true_area = np.concatenate(all_true)

label_prob = np.concatenate(all_label)

pair_image = np.concatenate(pair_image)

pair_fold = np.array(pair_fold)

print(
    'number of validation pairs (image, defect):',
    true_area.size,
)


MIN_AREAS = [0, 50, 100, 200, 300]

GATES = [0.0, 0.3, 0.5, 0.7]

def score_for_settings(c, t, min_area, gate):
    predicted = (area[t][:, c] >= max(min_area, 1)) & (
        label_prob[:, c] >= gate
    )
    has_defect = true_area[:, c] > 0
    dice = np.where(
        predicted,
        2
        * overlap[t][:, c]
        / (area[t][:, c] + true_area[:, c] + 1e-9),
        0,
    )
    mean_dice = dice[has_defect].mean()
    false_rate = (predicted & ~has_defect).sum() / (
        ~has_defect
    ).sum()
    return 0.7 * mean_dice + 0.3 * (1 - false_rate)

best_thr = []

best_min_area = []

best_gate = []

for c in range(4):
    best_value = -1
    for t in THRESHOLDS:
        for min_area in MIN_AREAS:
            for gate in GATES:
                value = score_for_settings(
                    c, t, min_area, gate
                )
                if value > best_value:
                    best_value = value
                    chosen = (t, min_area, gate)
    best_thr.append(chosen[0])
    best_min_area.append(chosen[1])
    best_gate.append(chosen[2])
    print(
        CLASSES[c],
        '-> threshold',
        chosen[0],
        '| min area',
        chosen[1],
        '| gate',
        chosen[2],
    )


dice_all = np.zeros(true_area.shape)

predicted_all = np.zeros(true_area.shape, dtype=bool)

for c in range(4):
    t = best_thr[c]
    big_enough = area[t][:, c] >= max(best_min_area[c], 1)
    sure_enough = label_prob[:, c] >= best_gate[c]
    predicted_all[:, c] = big_enough & sure_enough
    pair_dice = (
        2
        * overlap[t][:, c]
        / (area[t][:, c] + true_area[:, c] + 1e-9)
    )
    dice_all[:, c] = np.where(
        predicted_all[:, c], pair_dice, 0
    )

has_all = true_area > 0

mean_dice = dice_all[has_all].mean()

false_rate = (predicted_all & ~has_all).sum() / (
    ~has_all
).sum()

print(
    'VALIDATION SCORE',
    round(0.7 * mean_dice + 0.3 * (1 - false_rate), 4),
    '| dice',
    round(mean_dice, 4),
    '| false alarm rate',
    round(false_rate, 4),
)

for c in range(4):
    dice_of_defect = dice_all[has_all[:, c], c].mean()
    found_share = predicted_all[has_all[:, c], c].mean()
    print(
        CLASSES[c],
        'dice on images that have it:',
        round(dice_of_defect, 3),
        '| defects found:',
        round(found_share, 2),
    )


def mask_or_empty(mask, label_value, c):
    big_enough = mask.sum() >= max(best_min_area[c], 1)
    sure_enough = label_value >= best_gate[c]
    if big_enough and sure_enough:
        return mask_to_rle(mask)
    return ' '

test_loader = DataLoader(
    DefectDataset(np.arange(len(test_ids)), test_images),
    batch_size=8,
    shuffle=False,
    num_workers=2,
)

threshold_tensor = torch.tensor(
    best_thr, dtype=torch.float32, device=device
).view(1, 4, 1, 1)

answers = {}

position = 0

for images, _ in test_loader:
    images = images.to(device)
    probabilities, labels = average_prediction(
        list(models.values()), images
    )
    masks = (
        (probabilities > threshold_tensor)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    labels = labels.cpu().numpy()
    for b in range(masks.shape[0]):
        for c in range(4):
            key = (test_ids[position + b], CLASSES[c])
            answers[key] = mask_or_empty(
                masks[b, c], labels[b, c], c
            )
    position = position + masks.shape[0]

submission = pd.read_csv(sample_csv)

rle_column = []

for i in range(len(submission)):
    key = (
        submission['image_id'][i],
        submission['defect_type'][i],
    )
    rle_column.append(answers.get(key, ' '))

submission['mask_rle'] = rle_column

submission.to_csv(
    '/kaggle/working/submission.csv', index=False
)

print(submission.head())
