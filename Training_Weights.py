# =========================
# TommyBot Full Code (Colab)
# ========================
from google.colab import drive
drive.mount("/content/drive")

import os, json, random
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, Subset, WeightedRandomSampler
from torchvision import transforms, models
import torchvision.transforms.functional as F

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score

from pycocotools import mask as coco_mask
from thop import profile


# -------------------------
# PATHS / DEVICE
# -------------------------
DATA_DIR   = "/content/drive/MyDrive/Colab_Notebooks/Ensemble"
SEG_IMG_DIR = os.path.join(DATA_DIR, "mask")
COCO_JSON   = os.path.join(DATA_DIR, "_annotations.coco.json")
VOLTAGE_CSV = os.path.join(DATA_DIR, "v.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)
print("SEG_IMG_DIR exists:", os.path.isdir(SEG_IMG_DIR))
print("COCO_JSON exists:", os.path.isfile(COCO_JSON))
print("VOLTAGE_CSV exists:", os.path.isfile(VOLTAGE_CSV))


# -------------------------
# AUGMENT: RandomDarken
# -------------------------
class RandomDarken:
    def __init__(self, p=0.5, b_range=(0.4, 0.9), c_range=(0.6, 1.1)):
        self.p = p
        self.b_range = b_range
        self.c_range = c_range

    def __call__(self, img):
        if random.random() > self.p:
            return img
        b = random.uniform(*self.b_range)   # brightness factor
        c = random.uniform(*self.c_range)   # contrast factor
        img = F.adjust_brightness(img, b)
        img = F.adjust_contrast(img, c)
        return img


# -------------------------
# COCO Segmentation Dataset
# -------------------------
class CocoCrackSegDataset(Dataset):
    def __init__(self, img_dir, coco_json_path, img_tfms=None, mask_tfms=None, ignore_categories=("normal",)):
        self.img_dir = img_dir
        self.img_tfms = img_tfms
        self.mask_tfms = mask_tfms

        with open(coco_json_path, "r") as f:
            coco = json.load(f)

        self.cat_id_to_name = {c["id"]: c["name"].strip().lower() for c in coco["categories"]}
        self.ignore_cats = set([c.strip().lower() for c in ignore_categories])

        self.images = coco["images"]
        self.anns_by_img = {}
        for ann in coco["annotations"]:
            self.anns_by_img.setdefault(ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def _ann_is_defect(self, ann):
        cid = ann.get("category_id", None)
        if cid is None:
            return False
        name = self.cat_id_to_name.get(cid, "").strip().lower()
        return name not in self.ignore_cats

    def _decode_defect_mask(self, img_info):
        h, w = img_info["height"], img_info["width"]
        mask = np.zeros((h, w), dtype=np.uint8)

        anns = self.anns_by_img.get(img_info["id"], [])
        if not anns:
            return mask

        for ann in anns:
            if not self._ann_is_defect(ann):
                continue
            seg = ann.get("segmentation", None)
            if seg is None:
                continue

            # polygon
            if isinstance(seg, list):
                temp = Image.new("L", (w, h), 0)
                draw = ImageDraw.Draw(temp)
                for poly in seg:
                    pts = [(poly[i], poly[i+1]) for i in range(0, len(poly), 2)]
                    draw.polygon(pts, fill=255)
                mask = np.maximum(mask, np.array(temp, dtype=np.uint8))

            # rle
            elif isinstance(seg, dict):
                try:
                    if isinstance(seg.get("counts"), list):
                        rle = coco_mask.frPyObjects(seg, h, w)
                        binmask = coco_mask.decode(rle)
                    else:
                        binmask = coco_mask.decode(seg)
                    if binmask is None:
                        continue
                    if binmask.ndim == 3:
                        binmask = binmask[:, :, 0]
                    mask = np.maximum(mask, (binmask * 255).astype(np.uint8))
                except Exception:
                    continue

        return mask

    def __getitem__(self, idx):
        img_info = self.images[idx]
        img_path = os.path.join(self.img_dir, img_info["file_name"])

        img = Image.open(img_path).convert("RGB")
        mask_np = self._decode_defect_mask(img_info)
        mask = Image.fromarray(mask_np).convert("L")

        if self.img_tfms:
            img = self.img_tfms(img)
        if self.mask_tfms:
            mask = self.mask_tfms(mask)
        else:
            mask = torch.from_numpy(mask_np).float().unsqueeze(0) / 255.0

        mask = (mask > 0).float()
        return img, mask


# -------------------------
# CrackNet
# -------------------------
class CrackNet(nn.Module):
    def __init__(self):
        super().__init__()

        def C(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            )

        self.enc1 = C(3, 64)
        self.enc2 = C(64, 128)
        self.enc3 = C(128, 256)

        self.pool = nn.MaxPool2d(2)
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec2 = C(256 + 128, 128)
        self.dec1 = C(128 + 64, 64)
        self.out  = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        d2 = self.dec2(torch.cat([self.up(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return torch.sigmoid(self.out(d1))


# -------------------------
# Seg losses + thresholds
# -------------------------
bce = nn.BCELoss()

def soft_dice_loss(prob, target, eps=1e-7):
    inter = (prob * target).sum(dim=(1,2,3))
    union = prob.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    dice = (2*inter + eps) / (union + eps)
    return 1 - dice.mean()

def seg_loss(prob, target, w_dice=0.5):
    return (1-w_dice)*bce(prob, target) + w_dice*soft_dice_loss(prob, target)

def adaptive_threshold(prob_map, k=1.0, tau_min=0.1, tau_max=0.9):
    mu = prob_map.mean()
    sigma = prob_map.std()
    tau = mu + k * sigma
    return torch.clamp(tau, tau_min, tau_max)

def dice_score(prob, target, k=1.0, eps=1e-7):
    B = prob.shape[0]
    preds = []
    for i in range(B):
        tau = adaptive_threshold(prob[i,0], k)
        preds.append((prob[i,0] > tau).float())
    pred = torch.stack(preds).unsqueeze(1)
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    return ((2*inter + eps) / (union + eps)).mean().item()


def calibrate_threshold_pixels(unet, loader, device, k_gate=1.0):
    y_true, scores = [], []
    unet.eval()
    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            probs = unet(imgs)
            for i in range(imgs.size(0)):
                gt_present = (masks[i].sum().item() > 0)
                y_true.append(int(gt_present))
                pm = probs[i,0]
                tau = adaptive_threshold(pm, k=k_gate)
                scores.append((pm > tau).sum().item())

    y_true = np.array(y_true)
    scores = np.array(scores)

    candidates = np.unique(scores)
    best = {"thr": None, "f1": -1, "prec": None, "rec": None}

    for thr in candidates:
        y_pred = (scores > thr).astype(int)
        f1v = f1_score(y_true, y_pred, zero_division=0)
        if f1v > best["f1"]:
            best["f1"] = f1v
            best["thr"] = float(thr)
            best["prec"] = precision_score(y_true, y_pred, zero_division=0)
            best["rec"]  = recall_score(y_true, y_pred, zero_division=0)

    print(f"Best CRACK_THR_PIXELS={best['thr']} | F1={best['f1']:.4f} | P={best['prec']:.4f} | R={best['rec']:.4f}")
    return best["thr"]


# -------------------------
# Voltage mapping + dataset
# -------------------------
voltage_df = pd.read_csv(VOLTAGE_CSV)
voltage_df.columns = ["Voltage", "Class"]

scaler = StandardScaler()
voltage_values = scaler.fit_transform(voltage_df[["Voltage"]].values)

voltage_map = {}
for i, row in voltage_df.iterrows():
    cls = str(row["Class"]).strip().lower()
    voltage_map[cls] = torch.tensor(voltage_values[i], dtype=torch.float32)

V_DIM = 1

from torchvision.datasets import ImageFolder

class ImageVoltageDataset(ImageFolder):
    def __init__(self, root, transform=None, voltage_map=None, v_dim=1):
        super().__init__(root, transform)
        self.voltage_map = voltage_map or {}
        self.v_dim = v_dim

    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        class_name = self.classes[label].strip().lower()
        voltage = self.voltage_map.get(class_name, torch.zeros(self.v_dim))
        return img, label, voltage


# -------------------------
# CBAM + Backbones
# -------------------------
class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        r = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, r, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(r, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg = self.mlp(self.avg_pool(x))
        mx  = self.mlp(self.max_pool(x))
        x = x * torch.sigmoid(avg + mx)

        avg2 = torch.mean(x, dim=1, keepdim=True)
        mx2, _ = torch.max(x, dim=1, keepdim=True)
        s = torch.cat([avg2, mx2], dim=1)
        x = x * torch.sigmoid(self.spatial(s))
        return x


class EfficientNetB0_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = self.backbone.features
        self.cbam = CBAM(80)  # you used i==4 for B0, output channels ~80
        self.pool = self.backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, num_classes),
        )

    def forward(self, x):
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 4:
                x = self.cbam(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class EfficientNetV2S_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        self.features = self.backbone.features
        self.cbam = CBAM(128)  # if you get shape errors, change this to match feature channels at i==4
        self.pool = self.backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1280, num_classes),
        )

    def forward(self, x):
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 4:
                x = self.cbam(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# -------------------------
# VoltageNet
# -------------------------
class VoltageNet(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        return self.net(x)


# -------------------------
# Fusion functions
# -------------------------
def fuse_probs_classwise(img_probs, volt_probs, beta=0.2, alpha_min=0.7, alpha_max=1.3):
    B, C = img_probs.shape
    p0 = 1.0 / C
    alpha = 1.0 + beta * (volt_probs - p0)
    alpha = torch.clamp(alpha, alpha_min, alpha_max)
    fused = img_probs * alpha
    fused = fused / fused.sum(dim=1, keepdim=True)
    return fused

def fuse_with_gating(img_probs, volt_probs, beta=0.2, conf_thresh=0.6, alpha_min=0.7, alpha_max=1.3):
    img_conf, _ = img_probs.max(dim=1)
    use = img_conf < conf_thresh
    fused = img_probs.clone()
    if use.any():
        fused[use] = fuse_probs_classwise(img_probs[use], volt_probs[use], beta=beta, alpha_min=alpha_min, alpha_max=alpha_max)
    return fused


# -------------------------
# Train VoltageNet (class->voltage table)
# -------------------------
def train_voltage_model(train_ds, voltage_values, voltage_df, v_dim, device, epochs=20):
    num_classes = len(train_ds.classes)
    model = VoltageNet(v_dim, num_classes).to(device)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    voltages = torch.tensor(voltage_values, dtype=torch.float32)
    class_to_idx_lower = {k.lower(): v for k, v in train_ds.class_to_idx.items()}
    labels = torch.tensor([class_to_idx_lower[str(c).strip().lower()] for c in voltage_df["Class"]], dtype=torch.long)

    loader = DataLoader(torch.utils.data.TensorDataset(voltages, labels), batch_size=64, shuffle=True)

    for ep in range(epochs):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for vb, lb in loader:
            vb, lb = vb.to(device), lb.to(device)
            opt.zero_grad()
            out = model(vb)
            loss = crit(out, lb)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            pred = out.argmax(dim=1)
            correct += (pred == lb).sum().item()
            total += lb.size(0)
        print(f"[VoltageNet] {ep+1}/{epochs} loss={loss_sum/len(loader):.4f} acc={100*correct/total:.2f}%")

    return model


# -------------------------
# Train Vision Model (B0 or V2S) using fused validation metric
# -------------------------
def train_vision_model(model, voltage_model, train_loader, val_loader, device,
                      epochs=15, lr=3e-4, unfreeze_at=2, lr_after_unfreeze=3e-5):
    for p in model.features.parameters():
        p.requires_grad = False

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_acc = 0.0
    best_state = None

    for epoch in range(epochs):
        if epoch == unfreeze_at:
            print("Unfreezing backbone...")
            for p in model.features.parameters():
                p.requires_grad = True
            for g in optimizer.param_groups:
                g["lr"] = lr_after_unfreeze

        model.train()
        tr_loss = 0.0
        for imgs, labels, volt in tqdm(train_loader, desc=f"[CLS] Epoch {epoch+1}/{epochs}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        voltage_model.eval()

        y_true, y_pred = [], []
        with torch.no_grad():
            for imgs, labels, volt in val_loader:
                imgs = imgs.to(device)
                volt = volt.to(device)

                img_logits = model(imgs)
                img_probs  = torch.softmax(img_logits, dim=1)

                volt_logits = voltage_model(volt)
                volt_probs  = torch.softmax(volt_logits, dim=1)

                fused_probs = fuse_with_gating(img_probs, volt_probs)
                fused_preds = fused_probs.argmax(dim=1).cpu().numpy().tolist()

                y_pred.extend(fused_preds)
                y_true.extend(labels.numpy().tolist())

        val_acc = accuracy_score(y_true, y_pred)
        print(f"[CLS] Epoch {epoch+1} train_loss={tr_loss/len(train_loader):.4f} fused_val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            print(f" New best fused val acc = {best_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# -------------------------
# Eval helpers + table (Table 2 style)
# -------------------------
def acc_recall(y_true, y_pred, average="macro"):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
    }

def eval_cracknet_gate(unet, loader, device, crack_thr_pixels, k_gate=1.0):
    y_true, y_pred = [], []
    unet.eval()
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            probs = unet(imgs)
            for i in range(imgs.size(0)):
                gt_present = int(masks[i].sum().item() > 0)
                pm = probs[i,0]
                tau = adaptive_threshold(pm, k=k_gate)
                score = (pm > tau).sum().item()
                pred_present = int(score > crack_thr_pixels)
                y_true.append(gt_present)
                y_pred.append(pred_present)

    return {
        "acc": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }

def eval_voltagenet(voltage_model, loader, device):
    y_true, y_pred = [], []
    voltage_model.eval()
    with torch.no_grad():
        for imgs, labels, volt in loader:
            volt = volt.to(device)
            logits = voltage_model(volt)
            pred = logits.argmax(dim=1).cpu().numpy().tolist()
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(pred)
    return acc_recall(y_true, y_pred, average="macro")

def eval_vision_only(model, loader, device):
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels, volt in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            pred = logits.argmax(dim=1).cpu().numpy().tolist()
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(pred)
    return acc_recall(y_true, y_pred, average="macro")

def eval_tommybot_pipeline(unet, vision_model, voltage_model, loader,
                           device, crack_thr_pixels,
                           k_gate=1.0, beta=0.2, conf_thresh=0.6,
                           alpha_min=0.7, alpha_max=1.3):
    y_true, y_pred = [], []

    unet.eval(); vision_model.eval(); voltage_model.eval()

    with torch.no_grad():
        for imgs, labels, volt in loader:
            for i in range(imgs.size(0)):
                img_i = imgs[i].to(device)
                label_i = int(labels[i].item())
                volt_i = volt[i].to(device)

                pm = unet(img_i.unsqueeze(0))[0,0]
                tau = adaptive_threshold(pm, k=k_gate)
                score = (pm > tau).sum().item()
                crack_present = score > crack_thr_pixels

                y_true.append(label_i)

                if not crack_present:
                    y_pred.append(-1)
                    continue

                img_logits = vision_model(img_i.unsqueeze(0))
                img_probs  = torch.softmax(img_logits, dim=1)

                volt_logits = voltage_model(volt_i.unsqueeze(0))
                volt_probs  = torch.softmax(volt_logits, dim=1)

                fused_probs = fuse_with_gating(
                    img_probs, volt_probs,
                    beta=beta, conf_thresh=conf_thresh,
                    alpha_min=alpha_min, alpha_max=alpha_max
                )
                y_pred.append(int(fused_probs.argmax(dim=1).item()))

    acc = np.mean([t == p for t, p in zip(y_true, y_pred)])

    C = len(set(y_true))
    recalls = []
    for c in range(C):
        tp = sum((t==c and p==c) for t,p in zip(y_true,y_pred))
        fn = sum((t==c and p!=c) for t,p in zip(y_true,y_pred))
        recalls.append(tp / (tp+fn) if (tp+fn)>0 else 0.0)

    return {"acc": float(acc), "recall": float(np.mean(recalls))}

def count_params_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6

def gflops_safe(model_fn, state_dict=None, input_shape=(1,3,224,224), device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = model_fn().to(device).eval()
    if state_dict is not None:
        m.load_state_dict(state_dict)
    dummy = torch.randn(*input_shape).to(device)
    with torch.no_grad():
        macs, _ = profile(m, inputs=(dummy,), verbose=False)
    flops = 2 * macs
    return flops / 1e9

def make_results_table(unet, voltage_model, model_b0=None, model_v2s=None, loaders=None,
                       crack_thr_pixels=None, gflops_map=None):
    gflops_map = gflops_map or {}
    rows = []

    m_b = eval_cracknet_gate(unet, loaders["seg_bright"], DEVICE, crack_thr_pixels)
    m_d = eval_cracknet_gate(unet, loaders["seg_dark"],   DEVICE, crack_thr_pixels)
    rows.append({
        "Model": "CrackNet (gate)",
        "Bright Acc (%)": 100*m_b["acc"], "Bright Recall (%)": 100*m_b["recall"],
        "Dark Acc (%)":   100*m_d["acc"], "Dark Recall (%)":   100*m_d["recall"],
        "Params (M)": count_params_m(unet),
        "GFLOPs": gflops_map.get("CrackNet", None),
    })

    vb = eval_voltagenet(voltage_model, loaders["cls_bright"], DEVICE)
    vd = eval_voltagenet(voltage_model, loaders["cls_dark"],   DEVICE)
    rows.append({
        "Model": "Aux Voltage Classifier",
        "Bright Acc (%)": 100*vb["acc"], "Bright Recall (%)": 100*vb["recall"],
        "Dark Acc (%)":   100*vd["acc"], "Dark Recall (%)":   100*vd["recall"],
        "Params (M)": count_params_m(voltage_model),
        "GFLOPs": gflops_map.get("VoltageNet", 0.0),
    })

    for name, vis_model, key in [
        ("TommyBot with B0",  model_b0, "B0"),
        ("TommyBot with V2-S", model_v2s, "V2S"),
    ]:
        if vis_model is None:
            continue

        vis_b = eval_vision_only(vis_model, loaders["cls_bright"], DEVICE)
        vis_d = eval_vision_only(vis_model, loaders["cls_dark"],   DEVICE)

        rows.append({
            "Model": f"{name} (vision only)",
            "Bright Acc (%)": 100*vis_b["acc"], "Bright Recall (%)": 100*vis_b["recall"],
            "Dark Acc (%)":   100*vis_d["acc"], "Dark Recall (%)":   100*vis_d["recall"],
            "Params (M)": count_params_m(vis_model),
            "GFLOPs": gflops_map.get(key, None),
        })

        pipe_b = eval_tommybot_pipeline(unet, vis_model, voltage_model, loaders["cls_bright"], DEVICE, crack_thr_pixels)
        pipe_d = eval_tommybot_pipeline(unet, vis_model, voltage_model, loaders["cls_dark"],   DEVICE, crack_thr_pixels)

        rows.append({
            "Model": f"{name} (end-to-end)",
            "Bright Acc (%)": 100*pipe_b["acc"], "Bright Recall (%)": 100*pipe_b["recall"],
            "Dark Acc (%)":   100*pipe_d["acc"], "Dark Recall (%)":   100*pipe_d["recall"],
            "Params (M)": count_params_m(unet) + count_params_m(vis_model) + count_params_m(voltage_model),
            "GFLOPs": (gflops_map.get("CrackNet", 0.0) or 0.0) + (gflops_map.get(key, 0.0) or 0.0),
        })

    return pd.DataFrame(rows)


# =========================
# 1) DATALOADERS (classification)
# =========================
train_tfms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

val_tfms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

train_ds = ImageVoltageDataset(os.path.join(DATA_DIR, "train"), transform=train_tfms, voltage_map=voltage_map, v_dim=V_DIM)
val_ds   = ImageVoltageDataset(os.path.join(DATA_DIR, "valid"), transform=val_tfms,   voltage_map=voltage_map, v_dim=V_DIM)
test_ds  = ImageVoltageDataset(os.path.join(DATA_DIR, "test"),  transform=val_tfms,   voltage_map=voltage_map, v_dim=V_DIM)

NUM_CLASSES = len(train_ds.classes)
print("NUM_CLASSES:", NUM_CLASSES)
print("Classes:", train_ds.classes)

targets = np.array(train_ds.targets)
class_counts = np.bincount(targets)
class_weights = 1.0 / np.maximum(class_counts, 1)
sample_weights = class_weights[targets]
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=16, sampler=sampler, num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_ds,  batch_size=16, shuffle=False, num_workers=2)


# =========================
# 2) TRAIN VoltageNet
# =========================
voltage_model = train_voltage_model(train_ds, voltage_values, voltage_df, V_DIM, DEVICE, epochs=20)
torch.save(voltage_model.state_dict(), "best_voltage_model.pth")
print("Saved best_voltage_model.pth")


# =========================
# 3) TRAIN Vision models (choose one or both)
# =========================
TRAIN_B0  = True
TRAIN_V2S = True

model_b0 = None
model_v2s = None

if TRAIN_B0:
    model_b0 = EfficientNetB0_CBAM(NUM_CLASSES).to(DEVICE)
    model_b0 = train_vision_model(model_b0, voltage_model, train_loader, val_loader, DEVICE,
                                  epochs=15, lr=3e-4, unfreeze_at=2, lr_after_unfreeze=3e-5)
    torch.save(model_b0.state_dict(), "best_vision_model_b0.pth")
    print(" Saved best_vision_model_b0.pth")

if TRAIN_V2S:
    model_v2s = EfficientNetV2S_CBAM(NUM_CLASSES).to(DEVICE)
    model_v2s = train_vision_model(model_v2s, voltage_model, train_loader, val_loader, DEVICE,
                                   epochs=15, lr=3e-4, unfreeze_at=2, lr_after_unfreeze=3e-5)
    torch.save(model_v2s.state_dict(), "best_vision_model_v2s.pth")
    print(" Saved best_vision_model_v2s.pth")


# =========================
# 4) TRAIN CrackNet (segmentation)
# =========================
seg_img_tfms = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
seg_mask_tfms = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])

seg_ds = CocoCrackSegDataset(SEG_IMG_DIR, COCO_JSON, img_tfms=seg_img_tfms, mask_tfms=seg_mask_tfms)
n = len(seg_ds)
n_val = max(1, int(0.2*n))
n_train = n - n_val
seg_train, seg_val = random_split(seg_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

seg_train_loader = DataLoader(seg_train, batch_size=8, shuffle=True, num_workers=2)
seg_val_loader   = DataLoader(seg_val,   batch_size=8, shuffle=False, num_workers=2)

unet = CrackNet().to(DEVICE)
opt_seg = optim.AdamW(unet.parameters(), lr=1e-3, weight_decay=1e-4)

EPOCHS_SEG = 30
for epoch in range(EPOCHS_SEG):
    unet.train()
    tr_loss = 0.0
    for imgs, masks in seg_train_loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        opt_seg.zero_grad()
        probs = unet(imgs)
        loss = seg_loss(probs, masks, w_dice=0.5)
        loss.backward()
        opt_seg.step()
        tr_loss += loss.item()

    unet.eval()
    val_loss, val_d = 0.0, 0.0
    with torch.no_grad():
        for imgs, masks in seg_val_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            probs = unet(imgs)
            val_loss += seg_loss(probs, masks, w_dice=0.5).item()
            val_d += dice_score(probs, masks)

    val_loss /= max(len(seg_val_loader), 1)
    val_d    /= max(len(seg_val_loader), 1)
    print(f"[CrackNet] {epoch+1}/{EPOCHS_SEG} train_loss={tr_loss/len(seg_train_loader):.4f} val_loss={val_loss:.4f} val_dice={val_d:.4f}")

torch.save(unet.state_dict(), "cracknet.pth")
print("Saved cracknet.pth")


# =========================
# 5) Calibrate CRACK_THR_PIXELS
# =========================
CRACK_THR_PIXELS = calibrate_threshold_pixels(unet, seg_val_loader, DEVICE, k_gate=1.0)


# =========================
# 6) Build bright/dark eval loaders + print results table
# =========================
# Seg val (bright/dark) with same indices
seg_tfms_bright = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
seg_tfms_dark   = transforms.Compose([
    RandomDarken(p=1.0, b_range=(0.4, 0.7), c_range=(0.5, 1.0)),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])
seg_mask_tfms_eval = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])

seg_ds_base = CocoCrackSegDataset(SEG_IMG_DIR, COCO_JSON, img_tfms=seg_tfms_bright, mask_tfms=seg_mask_tfms_eval)
seg_train2, seg_val2 = random_split(seg_ds_base, [n_train, n_val], generator=torch.Generator().manual_seed(42))

seg_ds_bright = CocoCrackSegDataset(SEG_IMG_DIR, COCO_JSON, img_tfms=seg_tfms_bright, mask_tfms=seg_mask_tfms_eval)
seg_ds_dark   = CocoCrackSegDataset(SEG_IMG_DIR, COCO_JSON, img_tfms=seg_tfms_dark,   mask_tfms=seg_mask_tfms_eval)

seg_val_bright = Subset(seg_ds_bright, seg_val2.indices)
seg_val_dark   = Subset(seg_ds_dark,   seg_val2.indices)

seg_val_loader_bright = DataLoader(seg_val_bright, batch_size=8, shuffle=False, num_workers=2)
seg_val_loader_dark   = DataLoader(seg_val_dark,   batch_size=8, shuffle=False, num_workers=2)

# Classification test (bright/dark)
cls_tfms_bright = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])
cls_tfms_dark = transforms.Compose([
    RandomDarken(p=1.0, b_range=(0.4, 0.7), c_range=(0.5, 1.0)),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

test_ds_bright = ImageVoltageDataset(os.path.join(DATA_DIR, "test"), transform=cls_tfms_bright, voltage_map=voltage_map, v_dim=V_DIM)
test_ds_dark   = ImageVoltageDataset(os.path.join(DATA_DIR, "test"), transform=cls_tfms_dark,   voltage_map=voltage_map, v_dim=V_DIM)

test_loader_bright = DataLoader(test_ds_bright, batch_size=16, shuffle=False, num_workers=2)
test_loader_dark   = DataLoader(test_ds_dark,   batch_size=16, shuffle=False, num_workers=2)

# GFLOPs
unet_state = {k: v.cpu() for k, v in unet.state_dict().items()}
unet_g = gflops_safe(lambda: CrackNet(), unet_state, (1,3,224,224))

gflops_map = {"CrackNet": float(unet_g), "VoltageNet": 0.0, "B0": 0.0, "V2S": 0.0}

if model_b0 is not None:
    b0_state = {k: v.cpu() for k, v in model_b0.state_dict().items()}
    gflops_map["B0"] = float(gflops_safe(lambda: EfficientNetB0_CBAM(NUM_CLASSES), b0_state, (1,3,224,224)))

if model_v2s is not None:
    v2s_state = {k: v.cpu() for k, v in model_v2s.state_dict().items()}
    gflops_map["V2S"] = float(gflops_safe(lambda: EfficientNetV2S_CBAM(NUM_CLASSES), v2s_state, (1,3,224,224)))

loaders = {
    "seg_bright": seg_val_loader_bright,
    "seg_dark":   seg_val_loader_dark,
    "cls_bright": test_loader_bright,
    "cls_dark":   test_loader_dark,
}

df = make_results_table(
    unet=unet,
    voltage_model=voltage_model,
    model_b0=model_b0,
    model_v2s=model_v2s,
    loaders=loaders,
    crack_thr_pixels=CRACK_THR_PIXELS,
    gflops_map=gflops_map,
)

print(df.to_string(index=False))
# Save ONLY what you need to load on Jetson
bundle = {
    "num_classes": NUM_CLASSES,
    "classes": train_ds.classes,   # important: consistent label mapping
    "cracknet_state": unet.state_dict(),
    "voltage_state": voltage_model.state_dict(),
    "vision_b0_state": None if model_b0 is None else model_b0.state_dict(),
    "vision_v2s_state": None if model_v2s is None else model_v2s.state_dict(),

    # Keep your scaler so voltage normalization matches on Jetson
    "voltage_scaler_mean": scaler.mean_.tolist(),
    "voltage_scaler_scale": scaler.scale_.tolist(),

    # Keep your crack threshold too
    "crack_thr_pixels": float(CRACK_THR_PIXELS),
}

torch.save(bundle, "tommybot_bundle.pt")
print("Saved tommybot_bundle.pt")