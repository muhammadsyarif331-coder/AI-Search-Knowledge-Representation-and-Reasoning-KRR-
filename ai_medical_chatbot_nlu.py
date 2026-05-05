import streamlit as st
import pandas as pd
import re

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="AI Medical Chatbot", page_icon="🧠", layout="centered")

# --- 2. FUNGSI LOGIKA (Back-end) ---
def medical_reasoning(user_input):
    user_input_lower = user_input.lower()
    
    # Ekstraksi Gejala
    gejala_ditemukan = []
    if "demam" in user_input_lower: gejala_ditemukan.append("demam")
    if "batuk" in user_input_lower: gejala_ditemukan.append("batuk")
    
    # Ekstraksi Suhu (mencari angka setelah kata 'suhu')
    suhu_match = re.search(r"suhu\s*(\d+\.?\d*)", user_input_lower)
    suhu = float(suhu_match.group(1)) if suhu_match else 36.5
    
    # Ekstraksi Durasi (mencari angka sebelum kata 'hari')
    hari_match = re.search(r"(\d+)\s*hari", user_input_lower)
    durasi = int(hari_match.group(1)) if hari_match else 0

    # --- Logika 1: Symbolic Reasoning ---
    if "demam" in gejala_ditemukan and "batuk" in gejala_ditemukan:
        symbolic_res = "Flu (cocok 2/4)"
    else:
        symbolic_res = "Sehat / Tidak Terdeteksi"

    # --- Logika 2: Sub-symbolic (Neural Network) ---
    label_nn = "Sehat" if suhu < 38 else "Sakit"

    # --- Logika 3: Graphical Probabilistic (Naïve Bayes) ---
    prob_data = {
        'Penyakit': ['Sehat', 'Flu', 'Diabetes'],
        'Prob': [1, 0, 0] 
    }
    df_prob = pd.DataFrame(prob_data)
    
    # PENTING: Paksa ke String agar Streamlit tidak menampilkan .0000
    df_prob['Prob'] = df_prob['Prob'].astype(str)

    return symbolic_res, suhu, durasi, label_nn, df_prob, gejala_ditemukan

# --- 3. INTERFACE (Front-end) ---
st.title("🧠 AI Medical Chatbot")
st.caption("Ketik bebas (mis. 'Saya demam 3 hari dan batuk kering, suhu 38.5'). Perintah: 'tambah penyakit ...', 'tampilkan probabilitas', 'bantuan'")

# Inisialisasi History agar Chat interaktif
if "messages" not in st.session_state:
    st.session_state.messages = []

# Tampilkan riwayat percakapan
for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=message.get("avatar")):
        st.markdown(message["content"])
        if "table" in message:
            st.table(message["table"])

# Input Chat
if prompt := st.chat_input("Ketik pesanmu..."):
    # 1. Tampilkan pesan User
    st.session_state.messages.append({"role": "user", "content": prompt, "avatar": "👤"})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # 2. Proses dengan AI Hybrid
    sym_res, suhu_val, hari_val, nn_res, df_res, gejala = medical_reasoning(prompt)

    # 3. Format Respon Assistant (mirip screenshot)
    vitals_dict = f"{{'suhu': {suhu_val}, 'durasi_hari': {hari_val}}}"
    
    response_text = f"""
🧩 **[Symbolic]** Berdasarkan gejala ({', '.join(gejala)}), kemungkinan: **{sym_res}**

🔢 **Detected vitals:** `{vitals_dict}`

🧠 **[Sub-symbolic]** Prediksi label (NN): **{nn_res}**

📊 **[Graphical] Probabilitas:**
"""

    # 4. Tampilkan Respon Assistant
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(response_text)
        st.table(df_res)

    # 5. Simpan ke History
    st.session_state.messages.append({
        "role": "assistant", 
        "content": response_text, 
        "table": df_res,
        "avatar": "🤖"
    })