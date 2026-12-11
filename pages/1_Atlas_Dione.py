import json
from pathlib import Path

import streamlit as st

from src.common.clip_reasoner import answer_video


REPLAY = Path(__file__).resolve().parents[1] / "outputs/atlas_dione_streamlit_replay/reasoner_replay.json"

st.set_page_config(page_title="Atlas Dione", layout="wide")
st.title("Atlas Dione")
st.caption("Replay delle predizioni con intervalli annotati, evidenze e domande a Qwen.")


@st.cache_data
def load_replay(path, mtime):
    return json.loads(Path(path).read_bytes())


if not REPLAY.is_file():
    st.info("Genera il replay con il comando Atlas Dione descritto in docs/VIDEO_DEMO.md.")
    st.stop()

replay = load_replay(str(REPLAY), REPLAY.stat().st_mtime_ns)
recording = st.selectbox("Registrazione", sorted(replay["recordings"]))
timeline = replay["recordings"][recording]

st.dataframe([
    {"Inizio (s)": round(row["start"], 3), "Fine (s)": round(row["end"], 3), "Azione": row["action"],
     "Evidenze": " · ".join(" → ".join(item["phases"]) for item in row["evidence"])}
    for row in timeline
], hide_index=True, width="stretch")
st.download_button("Scarica la timeline", json.dumps(timeline, ensure_ascii=False, indent=2),
                   file_name="atlas_dione_timeline.json", mime="application/json")

if st.session_state.get("atlas_recording") != recording:
    st.session_state.update(atlas_recording=recording, atlas_chat=[])
question = st.chat_input("Chiedi quali azioni si vedono e a che tempo")
if question:
    st.session_state.atlas_chat.append(("user", question))
    try:
        with st.spinner("Qwen legge la timeline"):
            answer = answer_video(question, timeline, inference_sources=replay["inference_sources"],
                                  automatic=replay["automatic_segmentation"])
        st.session_state.atlas_chat.append(("assistant", answer))
    except (OSError, KeyError, TypeError, ValueError):
        st.error("Ollama non è disponibile. Puoi consultare la timeline sopra.")
for role, message in st.session_state.atlas_chat:
    with st.chat_message(role):
        st.markdown(message)
