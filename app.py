import streamlit as st


st.set_page_config(
    page_title="Klasifikasi Sampah",
    page_icon="♻️",
    layout="wide",
)

pages = [
    st.Page(
        "pages/1_Klasifikasi.py",
        title="Klasifikasi",
        icon="♻️",
        default=True,
    ),
    st.Page(
        "pages/2_Visualisasi_Proses.py",
        title="Visualisasi Proses",
        icon="🔎",
    ),
]

page = st.navigation(pages)
page.run()
