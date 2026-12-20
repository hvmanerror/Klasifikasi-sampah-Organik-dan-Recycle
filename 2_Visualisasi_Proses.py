import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


CLASS_NAMES = {0: "Organik", 1: "Recycle"}
COLOR_BINS = 32
LBP_POINTS = 8
MARGIN_THRESHOLD = 0.10

st.title("Visualisasi Proses Pengenalan")
st.write(
    "Halaman ini memperlihatkan tahapan ekstraksi fitur HOG, warna RGB/HSV, "
    "dan tekstur LBP dari gambar yang diunggah."
)

analysis = st.session_state.get("classification_analysis")
if analysis is None:
    st.info(
        "Belum ada gambar. Pilih halaman Klasifikasi dari menu navigasi "
        "untuk mengunggah gambar terlebih dahulu."
    )
    st.stop()

predicted_class = analysis["predicted_class"]
probability_by_class = analysis["probability_by_class"]

st.success(f"Hasil klasifikasi: **{CLASS_NAMES[predicted_class]}**")
st.caption(
    "Skor Random Forest belum dikalibrasi dan bukan jaminan prediksi benar. "
    "Model mengklasifikasikan seluruh frame, bukan mendeteksi objek satu per satu."
)

probability_columns = st.columns(len(CLASS_NAMES))
for column, (class_id, class_name) in zip(
    probability_columns,
    CLASS_NAMES.items(),
):
    column.metric(
        class_name,
        f"{probability_by_class.get(class_id, 0.0) * 100:.2f}%",
    )

score_margin = analysis["score_margin"]
if score_margin < MARGIN_THRESHOLD:
    st.warning(
        f"Skor kedua kelas berdekatan "
        f"(selisih {score_margin * 100:.2f}%). "
        "Prediksi perlu diperiksa ulang. Pastikan kategori "
        "objek pada gambar sesuai dengan kelas Organik atau "
        "Recycle. Untuk hasil yang lebih terarah, gunakan "
        "foto dengan satu objek utama yang terlihat jelas "
        "dan pencahayaan cukup. "
        "Ambang 10% hanya indikator eksperimen, "
        "bukan probabilitas terkalibrasi."
    )
else:
    st.caption(
        f"Selisih skor kedua kelas: {score_margin * 100:.2f}%. "
        "Ambang 10% hanya indikator eksperimen, bukan ambang keyakinan terkalibrasi."
    )

st.markdown("### 1. Gambar yang diunggah")
st.image(
    analysis["image_bytes"],
    caption=analysis["image_name"],
    width=400,
)
st.caption(
    "Semua objek dan latar pada gambar ikut menjadi masukan model. "
    "Untuk pengujian yang lebih terarah, gunakan satu objek utama dalam frame."
)

st.markdown("### 2. Resize menjadi 96 × 96 piksel")
st.image(
    analysis["resized_image"],
    caption="Gambar RGB setelah resize",
    width=288,
)
st.caption(
    "Ukuran diseragamkan agar setiap gambar menghasilkan jumlah fitur yang sama."
)

st.markdown("### 3. Grayscale untuk HOG dan LBP")
st.image(
    analysis["grayscale_image"],
    caption="Grayscale",
    width=288,
    clamp=True,
)
st.caption("Grayscale digunakan untuk menghitung pola gradien HOG dan tekstur LBP.")

st.markdown("### 4. Fitur bentuk dengan HOG")
st.image(
    analysis["hog_visualization"],
    caption="Visualisasi gradien HOG",
    width=288,
    clamp=True,
)
st.caption(
    "HOG menghasilkan 4.356 fitur dari arah gradien/tepi. "
    "Visualisasi ini bukan heatmap perhatian atau penjelasan keputusan Random Forest."
)

st.markdown("### 5. Histogram warna RGB")
rgb_bin_centers = (np.arange(COLOR_BINS, dtype=np.float32) + 0.5) * (
    256 / COLOR_BINS
)
rgb_figure, rgb_axis = plt.subplots(figsize=(8, 3))
for channel_name, color, label in (
    ("R", "#d62728", "Merah (R)"),
    ("G", "#2ca02c", "Hijau (G)"),
    ("B", "#1f77b4", "Biru (B)"),
):
    rgb_axis.plot(
        rgb_bin_centers,
        analysis["rgb_histograms"][channel_name],
        color=color,
        label=label,
    )
rgb_axis.set_xlabel("Intensitas warna (0–255)")
rgb_axis.set_ylabel("Proporsi piksel")
rgb_axis.set_title("Distribusi warna RGB")
rgb_axis.legend()
rgb_axis.grid(alpha=0.25)
rgb_figure.tight_layout()
st.pyplot(rgb_figure, clear_figure=True)
plt.close(rgb_figure)
st.caption("Histogram RGB menghasilkan 96 fitur: 32 bin untuk setiap kanal.")

st.markdown("### 6. Histogram warna HSV")
hsv_figure, hsv_axes = plt.subplots(1, 3, figsize=(12, 3))
for axis, channel_name, title, upper_bound, color in (
    (hsv_axes[0], "H", "Hue (0–179)", 180, "#d62728"),
    (hsv_axes[1], "S", "Saturation (0–255)", 256, "#2ca02c"),
    (hsv_axes[2], "V", "Value (0–255)", 256, "#1f77b4"),
):
    bin_centers = (np.arange(COLOR_BINS, dtype=np.float32) + 0.5) * (
        upper_bound / COLOR_BINS
    )
    axis.plot(
        bin_centers,
        analysis["hsv_histograms"][channel_name],
        color=color,
    )
    axis.set_title(title)
    axis.set_ylabel("Proporsi piksel")
    axis.grid(alpha=0.25)
hsv_axes[0].set_xlabel("Nilai hue")
hsv_axes[1].set_xlabel("Nilai saturation")
hsv_axes[2].set_xlabel("Nilai value")
hsv_figure.tight_layout()
st.pyplot(hsv_figure, clear_figure=True)
plt.close(hsv_figure)
st.caption("Histogram HSV menghasilkan 96 fitur tambahan.")

st.markdown("### 7. Tekstur lokal dengan LBP")
st.image(
    analysis["lbp_visualization"],
    caption="Pola lokal LBP (untuk visualisasi)",
    width=288,
    clamp=True,
)
lbp_bin_centers = np.arange(LBP_POINTS + 2, dtype=np.float32) + 0.5
lbp_figure, lbp_axis = plt.subplots(figsize=(8, 3))
lbp_axis.bar(
    lbp_bin_centers,
    analysis["lbp_histogram"],
    width=0.9,
    color="#9467bd",
)
lbp_axis.set_xticks(lbp_bin_centers)
lbp_axis.set_xticklabels(
    [str(index) for index in range(LBP_POINTS + 2)]
)
lbp_axis.set_xlabel("Bin pola LBP uniform")
lbp_axis.set_ylabel("Proporsi piksel")
lbp_axis.set_title("Histogram tekstur LBP")
lbp_axis.grid(axis="y", alpha=0.25)
lbp_figure.tight_layout()
st.pyplot(lbp_figure, clear_figure=True)
plt.close(lbp_figure)
st.caption("Histogram LBP menghasilkan 10 fitur tekstur lokal.")

st.markdown("### 8. Klasifikasi Random Forest")
st.write(
    "Model menggabungkan 4.356 fitur HOG, 96 fitur RGB, 96 fitur HSV, "
    "dan 10 fitur LBP menjadi total 4.558 fitur."
)
st.write(
    f"Prediksi untuk gambar ini: **{CLASS_NAMES[predicted_class]}**. "
    "Random Forest menggabungkan hasil banyak pohon keputusan; visualisasi "
    "fitur di atas menunjukkan masukan model, bukan alasan pasti untuk prediksi."
)
st.caption("Untuk mengunggah gambar lain, pilih Klasifikasi dari menu navigasi.")
