import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import os


# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Flood Detection Comparison",
    page_icon="⚔️",
    layout="wide"
)

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; background-color: #28a745; color: white; font-weight: bold; }
    div[data-testid="stMetricValue"] { font-size: 20px; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. HEADER ---
st.title("PENGOLAHAN CITRA DIGITAL")
st.title("⚔️ U-Net Standard vs Attention U-Net")
st.write("Sistem ini membandingkan hasil segmentasi banjir dari dua arsitektur Deep Learning secara real-time.")
st.write("---")

# --- 3. LOAD KEDUA MODEL SEKALIGUS ---
@st.cache_resource
def load_all_models():
    # 1. Cari tahu folder dimana file app.py ini berada
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Mundur satu langkah (..) lalu masuk ke folder 'models'
    # Jalur: app/../models/nama_file.h5
    path_unet = os.path.join(current_dir, '..', 'models', 'model_unet_banjir.h5')
    path_att = os.path.join(current_dir, '..', 'models', 'model_attention_unet_banjir.h5')

    # 3. Load Model
    model_1 = load_model(path_unet)
    model_2 = load_model(path_att)
    return model_1, model_2

try:
    with st.spinner("Menyiapkan kedua model AI..."):
        model_unet, model_att = load_all_models()
    st.toast("✅ Kedua Model Siap Diadu!", icon="🥊")
except Exception as e:
    st.error(f"❌ Error: Pastikan kedua file .h5 ada di folder 'models'.")

# --- 4. FUNGSI PENDUKUNG ---
def preprocess_image(image):
    img_resized = image.resize((128, 128))
    img_array = np.array(img_resized)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, img_resized

def create_overlay(original_img, mask):
    mask = np.array(mask).squeeze()
    height, width = mask.shape
    overlay_array = np.zeros((height, width, 4), dtype=np.uint8)
    
    # Warna Merah Transparan
    overlay_array[mask > 0] = [255, 0, 0, 100] 
    
    overlay_image = Image.fromarray(overlay_array, mode="RGBA")
    original_rgba = original_img.convert("RGBA")
    combined = Image.alpha_composite(original_rgba, overlay_image)
    return combined

# --- 5. INTERFACE UTAMA ---
uploaded_file = st.file_uploader("📂 Upload Foto Udara (Drone/Satelit)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Tampilkan Gambar Asli di Tengah Atas
    image = Image.open(uploaded_file).convert('RGB')
    
    col_center = st.columns([1, 2, 1])
    with col_center[1]:
        st.subheader("📸 Gambar Asli")
        st.image(image, use_container_width=True)
        
        # Tombol Eksekusi
        predict_btn = st.button("⚡ Mulai Komparasi Deteksi")

    if predict_btn:
        with st.spinner('⏳ Sedang menjalankan kedua model...'):
            # 1. Preprocessing (Cukup sekali untuk kedua model)
            processed_img, img_resized = preprocess_image(image)
            
            # 2. Prediksi Model 1 (Standard)
            pred_unet = model_unet.predict(processed_img)
            mask_unet = (pred_unet[0] > 0.5).astype(np.uint8).squeeze()
            
            # 3. Prediksi Model 2 (Attention)
            pred_att = model_att.predict(processed_img)
            mask_att = (pred_att[0] > 0.5).astype(np.uint8).squeeze()
            
            # 4. Buat Visualisasi
            overlay_unet = create_overlay(img_resized, mask_unet)
            overlay_att = create_overlay(img_resized, mask_att)
            
            # Hitung Persentase Banjir
            perc_unet = (np.sum(mask_unet) / (128*128)) * 100
            perc_att = (np.sum(mask_att) / (128*128)) * 100

        # --- TAMPILAN HASIL HEAD-TO-HEAD ---
        st.write("---")
        st.subheader("📊 Hasil Perbandingan")
        
        col1, col2 = st.columns(2)
        
        # Kolom Kiri: Standard U-Net
        with col1:
            st.info("🔹 **Model 1: Standard U-Net**")
            st.image(overlay_unet, caption="Segmentasi Standard U-Net", use_container_width=True)
            st.metric(label="Area Banjir Terdeteksi", value=f"{perc_unet:.2f}%")
            
        # Kolom Kanan: Attention U-Net
        with col2:
            st.warning("🔸 **Model 2: Attention U-Net**")
            st.image(overlay_att, caption="Segmentasi Attention U-Net", use_container_width=True)
            st.metric(label="Area Banjir Terdeteksi", value=f"{perc_att:.2f}%")
            
        # Analisis Singkat Otomatis
        st.write("---")
        diff = abs(perc_unet - perc_att)
        if diff < 1.0:
            st.success("💡 **Kesimpulan:** Kedua model memberikan hasil yang sangat mirip (Konsisten).")
        else:
            st.info(f"💡 **Kesimpulan:** Terdapat perbedaan persepsi sebesar {diff:.2f}% antara kedua model.")

# Footer
st.markdown("<br><br>", unsafe_allow_html=True)
st.caption("© Kelompok Igdo,Azzam,Yoga,Wildan,Seki,Ilham - Udinus")