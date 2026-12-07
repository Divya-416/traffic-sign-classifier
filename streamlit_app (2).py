# streamlit_app.py -- German Traffic Sign Classifier (Camera + Upload)
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, ImageDraw
from torchvision import transforms, models

SIZE = 96

CLASSES = [
    "Speed limit (20 km/h)", "Speed limit (30 km/h)", "Speed limit (50 km/h)",
    "Speed limit (60 km/h)", "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)", "Speed limit (120 km/h)",
    "No passing", "No passing for vehicles over 3.5 tons",
    "Right-of-way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5 tons prohibited", "No entry", "General caution",
    "Dangerous curve to the left", "Dangerous curve to the right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all speed and passing limits",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End of no passing by vehicles over 3.5 tons",
]


def build_model():
    m = models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, 43)
    return m


@st.cache_resource
def load_model():
    m = build_model()
    m.load_state_dict(torch.load("model.pth", map_location="cpu"))
    m.eval()
    return m


model = load_model()
tf = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def candidate_boxes(w, h):
    """Photo-la pala size/idathula square crops (sliding window)."""
    s = min(w, h)
    boxes = []
    for frac in (1.0, 0.7, 0.5, 0.35):
        side = max(int(s * frac), 16)
        stride = max(side // 2, 1)
        xs = list(range(0, max(w - side, 0) + 1, stride))
        ys = list(range(0, max(h - side, 0) + 1, stride))
        if xs[-1] != w - side and w - side > 0:
            xs.append(w - side)
        if ys[-1] != h - side and h - side > 0:
            ys.append(h - side)
        for y in ys:
            for x in xs:
                boxes.append((x, y, x + side, y + side))
    return boxes


def predict(img: Image.Image):
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((900, 900))  # speed ku
    boxes = candidate_boxes(*img.size)
    batch = torch.stack([tf(img.crop(b)) for b in boxes])
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)
    conf, _ = probs.max(dim=1)
    best = int(conf.argmax())
    top = torch.topk(probs[best], 3)
    results = [(CLASSES[i], float(p)) for p, i in zip(top.values, top.indices)]
    shown = img.copy()
    ImageDraw.Draw(shown).rectangle(boxes[best], outline=(0, 255, 0), width=3)
    return shown, results


def show(img):
    shown, results = predict(img)
    st.image(shown, caption="Green box = sign detect aana idam")
    name, conf = results[0]
    if conf < 0.6:
        st.warning(f"Sure illa ({conf * 100:.1f}%). Sign clear-ah theriyura photo try pannunga (German sign, 43 classes mattum).")
    else:
        st.success(f"Prediction: **{name}**  ({conf * 100:.1f}%)")
    for n, p in results:
        st.write(n)
        st.progress(min(p, 1.0))


st.set_page_config(page_title="German Traffic Sign Classifier", page_icon="🚦")
st.title("🚦 German Traffic Sign Classifier")
st.caption("Image Classification using AI - Automobile sector. Upload an image or capture a photo to identify German traffic signs.")

tab1, tab2 = st.tabs(["📷 Camera", "🖼️ Upload Image"])

with tab1:
    shot = st.camera_input("Traffic sign-a camera-la capture pannunga")
    if shot:
        show(Image.open(shot))

with tab2:
    up = st.file_uploader("Traffic sign image upload pannunga", type=["jpg", "jpeg", "png"])
    if up:
        show(Image.open(up))
