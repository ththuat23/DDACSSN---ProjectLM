import streamlit as st

from models.model_loader import load_model
from decoding.beam_search import beam_search_decode
from decoding.combined import combined_decode
from decoding.greedy import greedy_decode
from decoding.temperature import temperature_decode
from decoding.top_k import top_k_decode
from decoding.top_p import top_p_decode


@st.cache_resource
def get_model():
    return load_model()


st.title("Language Model Decoding")
st.write("Nhập prompt, chọn phương pháp giải mã và xem văn bản GPT-2 sinh ra.")

prompt = st.text_area(
    "Prompt",
    "Artificial intelligence is"
)

method = st.selectbox(
    "Phương pháp giải mã",
    [
        "Greedy Search",
        "Beam Search",
        "Temperature Sampling",
        "Top-k Sampling",
        "Top-p Sampling",
        "Temperature + Top-k",
        "Temperature + Top-p"
    ]
)

max_tokens = st.slider(
    "Số token tối đa muốn sinh",
    min_value=10,
    max_value=150,
    value=50
)
min_tokens = st.slider(
    "Số token tối thiểu muốn sinh",
    min_value=0,
    max_value=max_tokens,
    value=min(20, max_tokens)
)

parameters = {
    "max_new_tokens": max_tokens,
    "min_new_tokens": min_tokens
}

if method in {"Greedy Search", "Beam Search"}:
    prevent_repetition = st.checkbox(
        "Ngăn lặp trigram (no_repeat_ngram_size=3)",
        value=True
    )
    parameters["no_repeat_ngram_size"] = 3 if prevent_repetition else 0

if method == "Beam Search":
    parameters["beam_width"] = st.slider(
        "Beam width",
        min_value=1,
        max_value=10,
        value=5
    )
    parameters["length_penalty"] = st.slider(
        "Length penalty",
        min_value=0.0,
        max_value=1.5,
        value=0.6,
        step=0.1
    )
elif method == "Temperature Sampling":
    parameters["temperature"] = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=2.0,
        value=0.8,
        step=0.1
    )
elif method == "Top-k Sampling":
    parameters["top_k"] = st.slider(
        "Top-k",
        min_value=1,
        max_value=100,
        value=50
    )
elif method == "Top-p Sampling":
    parameters["top_p"] = st.slider(
        "Top-p",
        min_value=0.1,
        max_value=1.0,
        value=0.9,
        step=0.05
    )
elif method == "Temperature + Top-k":
    parameters["temperature"] = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=2.0,
        value=0.8,
        step=0.1
    )
    parameters["top_k"] = st.slider(
        "Top-k",
        min_value=1,
        max_value=100,
        value=50
    )
elif method == "Temperature + Top-p":
    parameters["temperature"] = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=2.0,
        value=0.8,
        step=0.1
    )
    parameters["top_p"] = st.slider(
        "Top-p",
        min_value=0.1,
        max_value=1.0,
        value=0.9,
        step=0.05
    )

if st.button("Sinh văn bản"):
    if not prompt.strip():
        st.warning("Vui lòng nhập prompt trước khi sinh văn bản.")
    else:
        decode_functions = {
            "Greedy Search": greedy_decode,
            "Beam Search": beam_search_decode,
            "Temperature Sampling": temperature_decode,
            "Top-k Sampling": top_k_decode,
            "Top-p Sampling": top_p_decode,
            "Temperature + Top-k": combined_decode,
            "Temperature + Top-p": combined_decode
        }

        if method == "Temperature + Top-k":
            parameters["top_p"] = None
        elif method == "Temperature + Top-p":
            parameters["top_k"] = None

        with st.spinner("Đang tải mô hình và sinh văn bản..."):
            model, tokenizer = get_model()
            generated_text = decode_functions[method](
                model,
                tokenizer,
                prompt,
                **parameters
            )

        st.subheader("Văn bản được sinh")
        st.text_area(
            "Kết quả",
            value=generated_text,
            height=300,
            disabled=True
        )
