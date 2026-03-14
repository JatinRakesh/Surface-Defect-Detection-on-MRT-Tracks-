
# This code was deployed on Jetson Orin Nano
import time
import argparse
import cv2
import numpy as np
from PIL import Image
import sys
import glob
import threading
import serial

import torch
import torch.nn as nn
from torchvision import transforms, models
from flask import Flask, Response

print("Python:", sys.executable)
print("Torch File:", torch.__file__)
print("Torch ver:", torch.__version__, "CUDA?", torch.cuda.is_available())

torch.backends.cudnn.benchmark = True
cv2.setNumThreads(1)

app = Flask(__name__)


# =========================
# ESP32 SERIAL READER
# =========================

def start_esp32_reader(initial_voltage=0.0):
    latest = {
        "adc": None,
        "volts": float(initial_voltage),
    }
    lock = threading.Lock()

    def adc_to_volts(adc, vref=3.3):
        return (float(adc) / 4095.0) * vref

    def find_port():
        ports = sorted(glob.glob("/dev/ttyUSB*"))
        return ports[0] if ports else None

    def worker():
        while True:
            port = find_port()
            if port is None:
                time.sleep(1.0)
                continue

            try:
                ser = serial.Serial(port, 115200, timeout=1)
                time.sleep(1.5)
                print(f"[ESP32] Connected on {port}")
            except Exception as e:
                print("[ESP32] open error:", e)
                time.sleep(1.0)
                continue

            while True:
                try:
                    line = ser.readline().decode(errors="ignore").strip()
                except Exception:
                    break

                if not line:
                    continue

                try:
                    val = int(line)
                except Exception:
                    continue

                if 0 <= val <= 4095:
                    with lock:
                        latest["adc"] = val
                        latest["volts"] = adc_to_volts(val)

    threading.Thread(target=worker, daemon=True).start()
    return latest, lock


# =========================
# MODEL DEFS
# =========================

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
        mx = self.mlp(self.max_pool(x))
        x = x * torch.sigmoid(avg + mx)

        avg2 = torch.mean(x, dim=1, keepdim=True)
        mx2, _ = torch.max(x, dim=1, keepdim=True)
        s = torch.cat([avg2, mx2], dim=1)
        x = x * torch.sigmoid(self.spatial(s))
        return x


class EfficientNetB0_CBAM(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        self.features = self.backbone.features
        self.cbam = CBAM(80)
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
        self.backbone = models.efficientnet_v2_s(weights=None)
        self.features = self.backbone.features
        self.cbam = CBAM(128)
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
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.dec2 = C(256 + 128, 128)
        self.dec1 = C(128 + 64, 64)
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return torch.sigmoid(self.out(d1))


# =========================
# HELPERS
# =========================

def adaptive_threshold(prob_map, k=1.0, tau_min=0.1, tau_max=0.9):
    mu = prob_map.mean()
    sigma = prob_map.std()
    tau = mu + k * sigma
    return torch.clamp(tau, tau_min, tau_max)


def fuse_probs_classwise(img_probs, volt_probs, beta=0.2, alpha_min=0.7, alpha_max=1.3):
    _, c = img_probs.shape
    p0 = 1.0 / c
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
        fused[use] = fuse_probs_classwise(
            img_probs[use],
            volt_probs[use],
            beta=beta,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
        )
    return fused


def detect_rail_box(frame):
    """
    Simple fixed vertical ROI.
    Adjust these 4 fractions if needed.
    """
    h, w = frame.shape[:2]
    x1 = int(0.36 * w)
    x2 = int(0.64 * w)
    y1 = int(0.10 * h)
    y2 = int(0.95 * h)
    return x1, y1, x2, y2


def open_camera():
    candidates = [
        "/dev/v4l/by-id/usb-JSK-0703-200721_Integrated_Camera-video-index0",
        "/dev/video0",
        "/dev/video1",
    ]

    for path in candidates:
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if cap.isOpened():
            print("Camera opened on:", path)
            return cap

        cap.release()

    raise RuntimeError("Could not open USB camera on any known path")


# =========================
# MAIN
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="tommybot_bundle.pt")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--voltage", type=float, default=0.0)
    ap.add_argument("--use_v2s", action="store_true")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()

    sensor_state, sensor_lock = start_esp32_reader(args.voltage)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DEVICE:", device)

    bundle = torch.load(args.bundle, map_location="cpu")

    num_classes = int(bundle["num_classes"])
    classes = bundle["classes"]
    crack_thr_pixels = float(bundle["crack_thr_pixels"])
    scaler_mean = float(bundle["voltage_scaler_mean"][0])
    scaler_scale = float(bundle["voltage_scaler_scale"][0])

    unet = CrackNet().to(device)
    unet.load_state_dict(bundle["cracknet_state"])
    unet.eval()

    voltage_model = VoltageNet(1, num_classes).to(device)
    voltage_model.load_state_dict(bundle["voltage_state"])
    voltage_model.eval()

    has_v2s = bundle["vision_v2s_state"] is not None
    has_b0 = bundle["vision_b0_state"] is not None

    if args.use_v2s and has_v2s:
        vision_model = EfficientNetV2S_CBAM(num_classes).to(device)
        vision_model.load_state_dict(bundle["vision_v2s_state"])
        print("Using vision model: V2S")
    else:
        if not has_b0:
            raise RuntimeError("Bundle has no B0 weights.")
        vision_model = EfficientNetB0_CBAM(num_classes).to(device)
        vision_model.load_state_dict(bundle["vision_b0_state"])
        print("Using vision model: B0")

    vision_model.eval()

    img_tfms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    seg_tfms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    def normalize_voltage(v):
        return (v - scaler_mean) / scaler_scale

    cap = open_camera()
    target_interval = 1.0 / max(args.fps, 0.1)

    def gen():
        last_time = time.time()
        smooth_fps = 0.0

        while True:
            loop_start = time.time()

            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None or frame_bgr.size == 0:
                time.sleep(0.01)
                continue

            # one yellow box only
            x1, y1, x2, y2 = detect_rail_box(frame_bgr)
            rail_bgr = frame_bgr[y1:y2, x1:x2]

            if rail_bgr is None or rail_bgr.size == 0:
                time.sleep(0.01)
                continue

            rail_rgb = cv2.cvtColor(rail_bgr, cv2.COLOR_BGR2RGB)
            rail_pil = Image.fromarray(rail_rgb)

            # Crack gate
            x_seg = seg_tfms(rail_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                pm = unet(x_seg)[0, 0]
                tau = adaptive_threshold(pm, k=1.0)
                crack_pixels = (pm > tau).sum().item()
                crack_present = crack_pixels > crack_thr_pixels

            if not crack_present:
                label = "NO_CRACK_DETECTED"
                conf = 1.0
            else:
                x_cls = img_tfms(rail_pil).unsqueeze(0).to(device)

                with sensor_lock:
                    volts = sensor_state["volts"]
                    adc_val = sensor_state["adc"]

                with torch.no_grad():
                    img_probs = torch.softmax(vision_model(x_cls), dim=1)

                    # If ESP32 is not connected, use a neutral prior
                    if adc_val is None:
                        volt_probs = torch.full_like(img_probs, 1.0 / num_classes)
                    else:
                        v_norm = normalize_voltage(volts)
                        v_t = torch.tensor([[v_norm]], dtype=torch.float32, device=device)
                        volt_probs = torch.softmax(voltage_model(v_t), dim=1)

                    fused = fuse_with_gating(
                        img_probs,
                        volt_probs,
                        beta=0.2,
                        conf_thresh=0.6
                    )
                    conf_t, idx_t = torch.max(fused[0], dim=0)

                label = str(classes[int(idx_t.item())])
                conf = float(conf_t.item())

            # Overlay values
            with sensor_lock:
                volts = sensor_state["volts"]
                adc_val = sensor_state["adc"]

            now = time.time()
            inst_fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            smooth_fps = inst_fps if smooth_fps == 0 else 0.9 * smooth_fps + 0.1 * inst_fps

            voltage_text = f"{volts:.2f}" if adc_val is not None else "NA"
            adc_text = str(adc_val) if adc_val is not None else "None"

            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 255), 2)

            overlay = f"{label} conf={conf:.2f} fps={smooth_fps:.1f} V={voltage_text} adc={adc_text}"
            cv2.putText(
                frame_bgr,
                overlay,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            ok, jpg = cv2.imencode(".jpg", frame_bgr)
            if not ok:
                time.sleep(0.01)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                jpg.tobytes() +
                b"\r\n"
            )

            elapsed = time.time() - loop_start
            if elapsed < target_interval:
                time.sleep(target_interval - elapsed)

    @app.route("/")
    def video():
        resp = Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")
        resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
        return resp

    @app.route("/view")
    def view():
        return """
        <html>
        <body style="margin:0; background:black; display:flex; justify-content:center; align-items:center; height:100vh;">
            <img src="/" style="width:100vw; height:100vh; object-fit:contain;" />
        </body>
        </html>
        """

    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()