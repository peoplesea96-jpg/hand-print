# pip install streamlit tensorflow streamlit-drawable-canvas Pillow pandas

import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import pandas as pd
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

st.title("MNIST 손글씨 인식 앱")

@st.cache_resource
# 모델을 한 번만 로드하도록 캐시

def get_model():
    return load_model("mnist_model.keras")

model = get_model()

# 초기화 키 관리
if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

if st.button("초기화"):
    st.session_state.canvas_key += 1

# 그리기 캔버스
canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",  # 흰 펜
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_key}",
)

if canvas_result.image_data is not None:
    # RGBA -> 그레이스케일
    img = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA").convert("L")
    # 캔버스에서는 흰 글씨/검정 배경 -> 모델이 기대하는 형태는 검정 글씨/흰 배경이므로 반전
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    img_arr = np.array(img) / 255.0
    img_arr = img_arr.reshape(1, 28, 28, 1)

    preds = model.predict(img_arr)
    preds = preds.flatten()
    pred_digit = np.argmax(preds)

    st.write(f"예측 숫자: **{pred_digit}**")

    prob_df = pd.DataFrame(preds, index=[str(i) for i in range(10)], columns=["probability"])
    st.bar_chart(prob_df)
