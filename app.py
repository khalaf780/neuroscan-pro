# NeuroScan PRO v6 – Fixed IndexError + cmap issue
# Author: Mahmoud Ahmed Khalaf

# Configuration (environment variables, see .env.example):
#   DATA_DIR   - folder containing the Kaggle LGG dataset (default: ./kaggle_3m)
#   MODEL_PATH - checkpoint file read/written by the app (default: ./best_model.pth)

import os
import glob
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms.functional as TF
from datetime import datetime
import pandas as pd

try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ─── Page Config ─────────────────────────────────────────────
st.set_page_config(page_title="NeuroScan PRO v6 Fixed", page_icon="🧠", layout="wide")

if not PDF_AVAILABLE:
    st.warning("لتفعيل تصدير PDF → pip install fpdf2")

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_3m"))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model.pth"))

st.markdown("""
    <style>
    .main {background-color: #f8fafc;}
    h1, h2, h3 {color: #1e40af;}
    </style>
""", unsafe_allow_html=True)

# ─── Attention Block ─────────────────────────────────────────
class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, 1), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, 1), nn.BatchNorm2d(F_int))
        self.psi   = nn.Sequential(nn.Conv2d(F_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi

# ─── Attention U-Net ─────────────────────────────────────────
class AttentionUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1):
        super().__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)
            )

        self.enc1 = conv_block(n_channels, 64)
        self.enc2 = conv_block(64, 128)
        self.enc3 = conv_block(128, 256)
        self.enc4 = conv_block(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(512, 1024)

        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.att4 = AttentionBlock(512, 512, 256)
        self.dec4 = conv_block(512 + 512, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.att3 = AttentionBlock(256, 256, 128)
        self.dec3 = conv_block(256 + 256, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.att2 = AttentionBlock(128, 128, 64)
        self.dec2 = conv_block(128 + 128, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.att1 = AttentionBlock(64, 64, 32)
        self.dec1 = conv_block(64 + 64, 64)

        self.final = nn.Conv2d(64, n_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d = self.up4(b)
        skip = self.att4(d, e4)
        d = self.dec4(torch.cat([d, skip], dim=1))

        d = self.up3(d)
        skip = self.att3(d, e3)
        d = self.dec3(torch.cat([d, skip], dim=1))

        d = self.up2(d)
        skip = self.att2(d, e2)
        d = self.dec2(torch.cat([d, skip], dim=1))

        d = self.up1(d)
        skip = self.att1(d, e1)
        d = self.dec1(torch.cat([d, skip], dim=1))

        return self.final(d)

# ─── Dataset ─────────────────────────────────────────────────
class BrainMRIDataset(Dataset):
    def __init__(self, image_paths, mask_paths, augment=False):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.augment = augment

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        msk = Image.open(self.mask_paths[idx]).convert("L")

        img = TF.resize(img, (256, 256))
        msk = TF.resize(msk, (256, 256))

        if self.augment and np.random.rand() > 0.4:
            if np.random.rand() > 0.5:
                img = TF.hflip(img)
                msk = TF.hflip(msk)

        img = TF.to_tensor(img)
        msk = (TF.to_tensor(msk) > 0.1).float()
        return img, msk

# ─── Utilities ───────────────────────────────────────────────
@st.cache_resource
def get_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AttentionUNet().to(device)
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            st.success("تم تحميل الموديل المدرب")
        except Exception as e:
            st.warning(f"فشل تحميل الوزن القديم: {e}")
    return model, device


def estimate_tumor_volume(mask_2d, voxel_spacing_mm=(1.0, 1.0, 5.0)):
    pixel_area = voxel_spacing_mm[0] * voxel_spacing_mm[1]
    thickness = voxel_spacing_mm[2]
    pixels = np.sum(mask_2d > 0.5)
    return pixels * pixel_area * thickness


def _latin1(text):
    """fpdf2 core fonts only support latin-1; replace anything else."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def create_pdf_report(patient_name, date_str, area_cm2, vol_mm3, conf):
    if not PDF_AVAILABLE: return None
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)
    pdf.cell(0, 10, text="NeuroScan AI Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(10)
    pdf.set_font("Helvetica", size=12)
    pdf.cell(0, 10, text=_latin1(f"Name: {patient_name}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 10, text=f"Date: {date_str}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    pdf.cell(0, 10, text=f"Approx. tumor area: {area_cm2:.2f} cm2", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 10, text=f"Approx. tumor volume: {vol_mm3:.1f} mm3", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 10, text=f"Mean model probability: {conf:.1%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(15)
    pdf.set_font("Helvetica", style="I", size=10)
    pdf.multi_cell(0, 10, text="Preliminary AI-generated report for research/education only. Not a medical device. Must be reviewed by a qualified physician.")
    return bytes(pdf.output())

# ─── Main ────────────────────────────────────────────────────
def main():
    st.title("🧠 NeuroScan PRO v6 – تشخيص الأورام الدماغية")

    DATA_PATH = DATA_DIR

    if not os.path.exists(DATA_PATH):
        st.error(f"مجلد البيانات غير موجود: {DATA_PATH} - set DATA_DIR (see README)")
        st.stop()

    # ─── التعديل المهم: فلترة الأزواج الصحيحة فقط ────────
    imgs_raw = sorted(glob.glob(os.path.join(DATA_PATH, "**", "*.tif"), recursive=True))
    
    imgs = []
    masks = []
    for img_path in imgs_raw:
        mask_path = img_path.replace(".tif", "_mask.tif")
        if os.path.exists(mask_path):
            imgs.append(img_path)
            masks.append(mask_path)

    if len(imgs) == 0:
        st.error("لم يتم العثور على أي أزواج (صورة + ماسك) صالحة")
        st.stop()

    if len(imgs) != len(masks):
        st.warning(f"تم العثور على {len(imgs)} صورة فقط لها ماسك مقابل (من أصل {len(imgs_raw)} صورة)")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🏥 التشخيص", "🧪 التدريب", "📊 استكشاف البيانات", "📈 متابعة الورم", "💬 المساعد الذكي"
    ])

    # ─── Dataset Browser ─────────────────────────────────────
    with tab3:
        st.subheader("متصفح البيانات")
        if len(imgs) > 0:
            idx = st.slider("اختر عينة", 0, len(imgs)-1, min(42, len(imgs)-1))
            c1, c2 = st.columns(2)
            c1.image(imgs[idx], caption="MRI", use_container_width=True)
            c2.image(masks[idx], caption="Mask", use_container_width=True)

    # ─── Training ─────────────────────────────────────────────
    with tab2:
        st.subheader("معمل تدريب النموذج")

        c1, c2, c3 = st.columns(3)
        epochs = c1.slider("عدد العصور", 5, 60, 12)
        lr = c2.number_input("معدل التعلم", 1e-5, 5e-3, 3e-4, format="%.6f")
        bs = c3.selectbox("حجم الدفعة", [2, 4, 8], index=1)

        if st.button("ابدأ / استكمل التدريب", type="primary"):
            with st.spinner("جاري تحضير البيانات..."):
                ds = BrainMRIDataset(imgs, masks, augment=True)
                n = len(ds)
                if n < 4:
                    st.error("عدد العينات قليل جدًا للتدريب (أقل من 4)")
                    st.stop()

                tr = int(n * 0.70)
                va = int(n * 0.15)
                te = n - tr - va
                if va == 0 or tr == 0:
                    st.warning("تقسيم البيانات غير متوازن – قد يؤثر على التحقق")
                train_ds, val_ds, _ = random_split(ds, [tr, va, te])

                train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
                val_loader   = DataLoader(val_ds,   batch_size=bs, shuffle=False,  num_workers=0)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = AttentionUNet().to(device)
            opt = optim.AdamW(model.parameters(), lr=lr)
            crit = nn.BCEWithLogitsLoss()

            best_dice = -1
            prog = st.progress(0)

            for ep in range(epochs):
                model.train()
                train_loss = 0.0
                for img, msk in train_loader:
                    img, msk = img.to(device), msk.to(device)
                    opt.zero_grad()
                    out = model(img)
                    loss = crit(out, msk)
                    loss.backward()
                    opt.step()
                    train_loss += loss.item()

                # Validation
                model.eval()
                val_dice_sum, n_samples = 0.0, 0
                with torch.no_grad():
                    for img, msk in val_loader:
                        if img.size(0) == 0: continue
                        img, msk = img.to(device), msk.to(device)
                        out = model(img)
                        p = (torch.sigmoid(out) > 0.5).float()
                        inter = (p * msk).sum(dim=(1,2,3))
                        union = p.sum(dim=(1,2,3)) + msk.sum(dim=(1,2,3))
                        dice = (2 * inter / (union + 1e-6)).mean().item()
                        val_dice_sum += dice * img.size(0)
                        n_samples += img.size(0)

                avg_val_dice = val_dice_sum / n_samples if n_samples > 0 else 0
                prog.progress((ep + 1) / epochs)
                st.write(f"عصر {ep+1}/{epochs} • Loss: {train_loss/len(train_loader):.4f} • Val Dice: {avg_val_dice:.4f}")

                if avg_val_dice > best_dice and avg_val_dice > 0:
                    best_dice = avg_val_dice
                    torch.save(model.state_dict(), MODEL_PATH)
                    st.success(f"تم حفظ أفضل نموذج – Dice {avg_val_dice:.4f}")

    # ─── Diagnosis ────────────────────────────────────────────
    with tab1:
        model, device = get_model()

        st.subheader("رفع وتحليل صورة MRI")

        uploaded = st.file_uploader("ارفع صورة MRI", type=["jpg","jpeg","png","tif"])

        if uploaded:
            img_pil = Image.open(uploaded).convert("RGB")
            tensor = TF.to_tensor(TF.resize(img_pil, (256,256))).unsqueeze(0).to(device)

            with torch.no_grad():
                logit = model(tensor)
                prob = torch.sigmoid(logit)
                pred_bin = (prob > 0.5).float().cpu().squeeze().numpy()

            conf = float(prob.mean())

            cols = st.columns(3)
            cols[0].image(img_pil, caption="الصورة الأصلية")

            heatmap = cv2.applyColorMap((pred_bin * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            cols[1].image(heatmap, caption="خريطة الحرارة")

            overlay = np.array(img_pil.resize((256,256)))
            color_mask = np.zeros_like(overlay)
            color_mask[pred_bin > 0.5] = [0, 180, 0]
            blended = cv2.addWeighted(overlay, 0.7, color_mask, 0.45, 0)
            cols[2].image(blended, caption="تراكب الورم")

            area_px = pred_bin.sum()
            area_cm2 = (area_px / (256*256)) * 25
            vol_mm3 = estimate_tumor_volume(pred_bin)

            m1, m2, m3 = st.columns(3)
            m1.metric("مساحة الورم (تقريبي)", f"{area_cm2:.2f} سم²")
            m2.metric("حجم الورم (تقريبي)", f"{vol_mm3:.1f} مم³")
            m3.metric("ثقة النموذج", f"{conf:.1%}")

            if PDF_AVAILABLE:
                pname = st.text_input("اسم المريض (اختياري)", "غير محدد")
                if st.button("تصدير تقرير PDF"):
                    pdf_bytes = create_pdf_report(pname, datetime.now().strftime("%Y-%m-%d"), area_cm2, vol_mm3, conf)
                    if pdf_bytes:
                        st.download_button("تحميل التقرير", pdf_bytes, "neuroscan_report.pdf", "application/pdf")

    # باقي التبويبات (متابعة الورم + المساعد) زي ما هي سابقاً
    with tab4:
        st.subheader("متابعة حجم الورم")
        if "tumor_history" not in st.session_state:
            st.session_state.tumor_history = []
        sz = st.number_input("الحجم المقاس", 0.0, 300.0, 5.0, step=0.5)
        d = st.date_input("تاريخ المسح")
        if st.button("إضافة"):
            st.session_state.tumor_history.append({"التاريخ": d, "الحجم": sz})
        if st.session_state.tumor_history:
            df = pd.DataFrame(st.session_state.tumor_history)
            st.line_chart(df.set_index("التاريخ"))

    with tab5:
        st.subheader("المساعد الذكي (للإرشاد فقط)")
        q = st.text_input("اسأل عن الورم / MRI / العلاج...")
        if q:
            ql = q.lower()
            if any(w in ql for w in ["ورم","tumor"]):
                st.info("الأورام الدماغية متنوعة... استشر جراح أعصاب أو أخصائي أورام.")
            elif any(w in ql for w in ["علاج","treatment"]):
                st.info("يعتمد على النوع والموقع: جراحة، إشعاع، كيماوي...")
            elif "mri" in ql or "تصوير" in ql:
                st.info("MRI هو الأفضل للأنسجة الرخوة...")
            else:
                st.write("يرجى استشارة طبيب مختص للحالة الشخصية.")

if __name__ == "__main__":
    if st.button("مسح بيانات الجلسة"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
    main()