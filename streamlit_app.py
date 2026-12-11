import hashlib
import json

import av
import streamlit as st

from src.common.clip_reasoner import answer_video, display_action, requests_timestamps
from src.common.feature_extraction import VideoFeatureExtractor
from src.video_demo import analyze_video, load_profile


st.set_page_config(page_title="Azioni nel video", layout="wide")
st.title("Azioni nel video")


@st.cache_resource
def shared_encoder():
    return VideoFeatureExtractor()


@st.cache_resource
def dataset_profile(dataset):
    return load_profile(dataset)


def _time(seconds):
    millis = round(seconds * 1000)
    minutes, rest = divmod(millis, 60_000)
    return f"{minutes:02d}:{rest / 1000:06.3f}"


def _plain_timeline(timeline, include_times=True):
    return [
        {"Etichetta": row["action"], "Azione": display_action(row["action"]),
         **({"Inizio": _time(row["start"]), "Fine": _time(row["end"])} if include_times else {})}
        for row in timeline
    ]


def _fallback(question, timeline):
    if not timeline:
        return "Non è stato possibile riconoscere azioni in questo video."
    include_times = requests_timestamps(question)
    return "\n".join(f"- {row['Azione']} (`{row['Etichetta']}`)" +
                      (f" · {row['Inizio']}–{row['Fine']}" if include_times else "")
                      for row in _plain_timeline(timeline, include_times))


def _display(result):
    for note in result["notes"]:
        st.info(note)
    if result["timeline"]:
        with st.expander("Azioni e tempi stimati"):
            rows = _plain_timeline(result["timeline"])
            st.dataframe(rows, hide_index=True, width="stretch")
            st.download_button("Scarica le azioni", json.dumps(rows, indent=2, ensure_ascii=False),
                               file_name="azioni.json", mime="application/json")


with st.sidebar:
    dataset = st.radio("Dataset", ["REASSEMBLE", "Baxter", "Atlas Dione"])

video_col, chat_col = st.columns([1.0, 1.15], gap="large")
with video_col:
    uploaded = st.file_uploader("Carica un video", type=["mp4", "mov", "mkv", "avi"], key="input_video")
    if uploaded is not None:
        st.video(uploaded)

with chat_col:
    ready = uploaded is not None
    launch = st.button("Estrai le azioni", disabled=not ready, type="primary")
    question = st.chat_input("Es. Che azioni vedi e quando avvengono?", disabled=not ready)
    if ready:
        video = uploaded.getvalue()
        key = (hashlib.sha256(video).hexdigest(), dataset)
        if st.session_state.get("analysis_key") != key:
            st.session_state.update(analysis_key=key, result=None, messages=[])
        if launch or question:
            text = question or "Descrivi tutte le azioni nel video in ordine cronologico."
            st.session_state.messages.append(("user", text))
            if st.session_state.result is None:
                status = st.empty()
                try:
                    st.session_state.result = analyze_video(
                        video, dataset, dataset_profile(dataset), shared_encoder(),
                        auto_segment=True, use_reasoner=dataset != "Atlas Dione",
                        baxter_cues=True, progress=status.info)
                except (FileNotFoundError, ValueError, OSError, RuntimeError, av.error.FFmpegError) as error:
                    st.error(str(error))
                finally:
                    status.empty()
            result = st.session_state.result
            if result:
                timeline = result["timeline"]
                answer = _fallback(text, timeline)
                if timeline:
                    try:
                        with st.spinner("Preparo la risposta"):
                            answer = answer_video(text, timeline, inference_sources=result["inference_sources"],
                                                  automatic=result["automatic_segmentation"])
                    except (OSError, KeyError, TypeError, ValueError):
                        st.info("La risposta discorsiva non è disponibile. Qui sotto trovi le azioni individuate.")
                st.session_state.messages.append(("assistant", answer))
        for role, message in st.session_state.messages:
            with st.chat_message(role):
                st.markdown(message)
        if st.session_state.result:
            _display(st.session_state.result)
