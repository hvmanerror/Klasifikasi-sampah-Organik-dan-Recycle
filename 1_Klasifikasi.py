import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from skimage.feature import hog, local_binary_pattern


OUTPUT_PATH = (
    Path(__file__).resolve().parents[2]
    / "Waste Classification Data"
    / "Hasil_Random_Forest"
)
MODEL_PATH = OUTPUT_PATH / "random_forest_hog_rgb_hsv_lbp_model_2kelas.pkl"
FEATURE_CONFIG_PATH = OUTPUT_PATH / "feature_config_hog_rgb_hsv_lbp.json"

IMAGE_SIZE = (96, 96)
HOG_ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)
COLOR_BINS = 32
LBP_POINTS = 8
LBP_RADIUS = 1
FEATURE_COUNT = 4558
MARGIN_THRESHOLD = 0.10
CLASS_NAMES = {0: "Organik", 1: "Recycle"}


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model optimized tidak ditemukan: {MODEL_PATH}. "
            "Jalankan Waste_Classification_Optimized.ipynb sampai cell penyimpanan model."
        )
    if not FEATURE_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Konfigurasi fitur tidak ditemukan: {FEATURE_CONFIG_PATH}. "
            "Jalankan notebook optimized sampai cell penyimpanan konfigurasi fitur."
        )

    with FEATURE_CONFIG_PATH.open("r", encoding="utf-8") as file:
        feature_config = json.load(file)

    expected_config = {
        "image_size": list(IMAGE_SIZE),
        "hog_orientations": HOG_ORIENTATIONS,
        "pixels_per_cell": list(PIXELS_PER_CELL),
        "cells_per_block": list(CELLS_PER_BLOCK),
        "color_bins": COLOR_BINS,
        "lbp_points": LBP_POINTS,
        "lbp_radius": LBP_RADIUS,
        "feature_count": FEATURE_COUNT,
        "class_mapping": {"0": "Organik", "1": "Recycle"},
    }
    for key, expected_value in expected_config.items():
        if feature_config.get(key) != expected_value:
            raise ValueError(
                f"Konfigurasi fitur tidak cocok untuk '{key}'. "
                f"Diharapkan {expected_value}, ditemukan {feature_config.get(key)}."
            )

    model = joblib.load(MODEL_PATH)
    if model.n_features_in_ != FEATURE_COUNT:
        raise ValueError(
            f"Model mengharapkan {model.n_features_in_} fitur, "
            f"sedangkan aplikasi menghasilkan {FEATURE_COUNT} fitur."
        )
    if set(model.classes_) != set(CLASS_NAMES):
        raise ValueError(
            "Model bukan model dua kelas yang diharapkan. "
            f"Label model ditemukan: {model.classes_.tolist()}"
        )
    return model


def normalized_histogram(
    values: np.ndarray,
    bins: int,
    value_range: tuple[int, int],
) -> np.ndarray:
    histogram, _ = np.histogram(values, bins=bins, range=value_range)
    histogram = histogram.astype(np.float32)
    return histogram / (histogram.sum() + 1e-8)


def extract_image_features(
    image_bytes: bytes,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
]:
    if not image_bytes:
        raise ValueError("File gambar kosong.")

    try:
        image_bgr = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
    except cv2.error as error:
        raise ValueError(
            "File rusak atau format gambar tidak didukung."
        ) from error

    if image_bgr is None or image_bgr.size == 0:
        raise ValueError(
            "File tidak dapat dibaca sebagai gambar. "
            "Pastikan file bukan gambar rusak."
        )
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Gambar harus memiliki tiga kanal warna.")

    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(
        image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    hog_features, hog_visualization = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
        visualize=True,
    )
    hog_features = hog_features.astype(np.float32)

    rgb_histograms = {
        channel_name: normalized_histogram(
            image[:, :, channel],
            COLOR_BINS,
            (0, 256),
        )
        for channel, channel_name in enumerate(("R", "G", "B"))
    }
    rgb_features = np.concatenate(list(rgb_histograms.values()))

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv_histograms = {
        "H": normalized_histogram(hsv[:, :, 0], COLOR_BINS, (0, 180)),
        "S": normalized_histogram(hsv[:, :, 1], COLOR_BINS, (0, 256)),
        "V": normalized_histogram(hsv[:, :, 2], COLOR_BINS, (0, 256)),
    }
    hsv_features = np.concatenate(list(hsv_histograms.values()))

    lbp = local_binary_pattern(
        gray,
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method="uniform",
    )
    lbp_histogram = normalized_histogram(
        lbp,
        bins=LBP_POINTS + 2,
        value_range=(0, LBP_POINTS + 2),
    )
    lbp_visualization = np.rint(
        lbp * (255 / (LBP_POINTS + 1))
    ).clip(0, 255).astype(np.uint8)

    features = np.concatenate(
        [hog_features, rgb_features, hsv_features, lbp_histogram]
    ).astype(np.float32)
    if features.size != FEATURE_COUNT:
        raise ValueError(
            f"Ekstraksi menghasilkan {features.size} fitur; "
            f"model optimized mengharapkan {FEATURE_COUNT}."
        )

    return (
        features,
        image,
        gray,
        hog_visualization,
        rgb_histograms,
        hsv_histograms,
        lbp_visualization,
        lbp_histogram,
    )


st.title("Klasifikasi Sampah")
st.write(
    "Unggah gambar untuk mengklasifikasikan sampah sebagai Organik atau Recycle."
)
st.caption(
    "Setelah hasil muncul, pilih halaman Visualisasi Proses pada menu navigasi "
    "untuk melihat tahapan analisis gambar."
)

try:
    model = load_model()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Model optimized belum siap: {error}")
    st.stop()

uploaded_image = st.file_uploader(
    "Pilih gambar",
    type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
)

if uploaded_image is not None:
    image_bytes = uploaded_image.getvalue()
    st.session_state.pop("classification_analysis", None)

    try:
        (
            features,
            resized_image,
            grayscale_image,
            hog_visualization,
            rgb_histograms,
            hsv_histograms,
            lbp_visualization,
            lbp_histogram,
        ) = extract_image_features(image_bytes)
        features = features.reshape(1, -1)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    predicted_class = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    score_margin = float(np.abs(probabilities[0] - probabilities[1]))
    probability_by_class = {
        int(class_id): float(probability)
        for class_id, probability in zip(model.classes_, probabilities)
    }

    if predicted_class not in CLASS_NAMES:
        raise ValueError(f"Label kelas model tidak dikenal: {predicted_class}")

    st.session_state["classification_analysis"] = {
        "image_name": uploaded_image.name,
        "image_bytes": image_bytes,
        "resized_image": resized_image,
        "grayscale_image": grayscale_image,
        "hog_visualization": hog_visualization,
        "rgb_histograms": rgb_histograms,
        "hsv_histograms": hsv_histograms,
        "lbp_visualization": lbp_visualization,
        "lbp_histogram": lbp_histogram,
        "predicted_class": predicted_class,
        "probability_by_class": probability_by_class,
        "score_margin": score_margin,
    }

analysis = st.session_state.get("classification_analysis")
if analysis is None:
    st.info("Unggah gambar untuk melihat hasil klasifikasi.")
else:
    predicted_class = analysis["predicted_class"]
    probability_by_class = analysis["probability_by_class"]

    st.success(f"Hasil klasifikasi: **{CLASS_NAMES[predicted_class]}**")
    st.caption("Skor Random Forest belum dikalibrasi dan bukan jaminan prediksi benar.")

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
