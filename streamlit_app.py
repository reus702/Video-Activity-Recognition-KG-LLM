import hashlib
import json

import av
import streamlit as st

from src.common.clip_reasoner import answer_video
from src.common.feature_extraction import VideoFeatureExtractor
from src.video_demo import analyze_video, load_profile


st.set_page_config(page_title="Azioni nel video", page_icon="🎞️", layout="wide")
st.title("Azioni nel video")
st.caption("Analisi offline di sequenze di manipolazione")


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


def _display(result):
    st.subheader("Azioni e timestamp")
    if not result["timeline"]:
        st.info("Non è stato possibile ricavare intervalli utilizzabili.")
    else:
        rows = [{"Inizio": _time(row["start"]), "Fine": _time(row["end"]), "Azione": row["action"],
                 "Evidenze": " · ".join(" → ".join(item["phases"]) for item in row["evidence"]) or "—"}
                for row in result["timeline"]]
        st.dataframe(rows, hide_index=True, width="stretch")
        for row in result["timeline"]:
            candidates = row.get("candidates")
            if not candidates:
                continue
            with st.expander(f"{_time(row['start'])} · {row['action']}"):
                st.write(f"Prima scelta RGB: {row['rgb_top']} · Prima scelta KG: {row['kg_top']}")
                for item in row["evidence"]:
                    for observation in item["observations"]:
                        st.write(f"{observation['phase']} · {observation['source']} · "
                                 f"{_time(observation['start_s'])}–{_time(observation['end_s'])}")
                if row["reasoner"].get("explanation"):
                    st.write(row["reasoner"]["explanation"])
                st.dataframe(candidates, hide_index=True, width="stretch")
    for note in result["notes"]:
        st.info(note)
    st.download_button("Scarica JSON", json.dumps(result, indent=2, ensure_ascii=False),
                       file_name="azioni.json", mime="application/json")


with st.sidebar:
    dataset = st.radio("Dataset", ["REASSEMBLE", "Baxter"])
    mode = st.radio("Contenuto del video", ["Una singola azione", "Più azioni · sperimentale"])
    automatic = mode.startswith("Più")
    qwen = st.toggle("Revisione e risposta con Qwen", value=True)
    baxter_mode = None
    if dataset == "REASSEMBLE":
        st.caption("Modello di riferimento per la camera al polso. Evidenze da RGB.")
    else:
        st.caption("Modello di riferimento per la camera sulla testa. RGB e traccia audio se presente.")
        if not automatic:
            baxter_mode = st.radio("Evidenze del grafo Baxter", ["Indizi dal video", "Telemetria della clip", "Baseline RGB"])
    if automatic:
        st.warning("I confini sono stimati da finestre RGB. I periodi di inattività non hanno una classe dedicata.")

video_col, chat_col = st.columns([1.0, 1.15], gap="large")
sensor_files = ()
with video_col:
    uploaded = st.file_uploader("Carica un video", type=["mp4", "mov", "mkv", "avi"], key="input_video")
    if uploaded is not None:
        st.video(uploaded)
    if baxter_mode == "Telemetria della clip":
        st.caption("Carica i due JSON originali della stessa clip Baxter.")
        sensor_files = (st.file_uploader("Stato della pinza", type=["json"], key="baxter_gripper"),
                        st.file_uploader("Stato dell’estremità del braccio", type=["json"], key="baxter_endpoint"))

with chat_col:
    ready = uploaded is not None and all(sensor_files)
    launch = st.button("Estrai le azioni", disabled=not ready, type="primary")
    question = st.chat_input("Es. Estraimi le azioni e indicami quando iniziano", disabled=not ready)
    if uploaded is not None:
        video = uploaded.getvalue()
        sensors = tuple(file.getvalue() for file in sensor_files if file is not None)
        key = (hashlib.sha256(video).hexdigest(), dataset, mode, qwen, baxter_mode,
               tuple(hashlib.sha256(sensor).hexdigest() for sensor in sensors))
        if st.session_state.get("analysis_key") != key:
            st.session_state.update(analysis_key=key, result=None, messages=[])
        if launch or question:
            text = question or "Estrai le azioni con i timestamp."
            st.session_state.messages.append(("user", text))
            if st.session_state.result is None:
                status = st.empty()
                try:
                    telemetry = tuple(json.loads(raw) for raw in sensors) if sensors else None
                    st.session_state.result = analyze_video(
                        video, dataset, dataset_profile(dataset), shared_encoder(),
                        auto_segment=automatic, use_reasoner=qwen, progress=status.info,
                        baxter_cues=baxter_mode == "Indizi dal video", baxter_telemetry=telemetry)
                except (FileNotFoundError, ValueError, OSError, RuntimeError, av.error.FFmpegError) as error:
                    st.error(str(error))
                finally:
                    status.empty()
            result = st.session_state.result
            if result:
                timeline = result["timeline"]
                lines = [f"- {_time(row['start'])}–{_time(row['end'])} · **{row['action']}**" for row in timeline]
                answer = "\n".join(lines) or "Nessun intervallo utilizzabile."
                if qwen and timeline:
                    try:
                        with st.spinner("Qwen prepara la risposta…"):
                            answer = answer_video(text, timeline, inference_sources=result["inference_sources"],
                                                  automatic=result["automatic_segmentation"])
                    except (OSError, KeyError, TypeError, ValueError):
                        st.info("Ollama non è disponibile. La tabella conserva il risultato della pipeline.")
                st.session_state.messages.append(("assistant", answer))
        for role, message in st.session_state.messages:
            with st.chat_message(role):
                st.markdown(message)
        if st.session_state.result:
            _display(st.session_state.result)
