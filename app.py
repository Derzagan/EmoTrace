"""EmoTrace — веб-интерфейс.

    streamlit run app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from emotrace import EmoTrace
from emotrace.config import ROOT
from emotrace.emotion import LABELS_RU

st.set_page_config(page_title="EmoTrace", page_icon="🎭", layout="wide")


@st.cache_resource
def get_app() -> EmoTrace:
    return EmoTrace()


def to_bgr(uploaded) -> np.ndarray | None:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


missing = [p for p in ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx")
           if not (ROOT / "weights" / p).exists()]
if missing:
    st.error("Нет моделей в weights/. Запустите: `python scripts/download_models.py`")
    st.stop()

app = get_app()

st.title("🎭 EmoTrace")
st.caption("Кто был в кадре и какие эмоции выражал — по видео, фото или веб-камере.")

tab_video, tab_photo, tab_gallery, tab_about = st.tabs(["📹 Видео", "📷 Фото / камера", "👥 База лиц", "ℹ️ О модели"])

# ---------------- Видео ----------------
with tab_video:
    up = st.file_uploader("Видео (mp4, avi, mov, mkv)", type=["mp4", "avi", "mov", "mkv", "webm"])
    c1, c2 = st.columns(2)
    max_sec = c1.number_input("Обработать первые N секунд (0 = всё)", 0, 3600, 60, step=10)
    step = c2.select_slider("Обрабатывать каждый N-й кадр", options=[1, 2, 3, 5], value=2,
                            help="На CPU 2–3 заметно ускоряют обработку почти без потери качества")
    if up and st.button("Анализировать", type="primary"):
        app.cfg["video"]["process_every_n_frames"] = step
        tmp_dir = Path(tempfile.mkdtemp(prefix="emotrace_"))
        src = tmp_dir / up.name
        src.write_bytes(up.getvalue())
        bar = st.progress(0.0, "Обработка...")
        report = app.analyze_video(src, out_video=tmp_dir / "annotated.mp4",
                                   progress=lambda p: bar.progress(p, f"Обработка... {p:.0%}"),
                                   max_seconds=max_sec or None)
        bar.empty()
        st.session_state["report"] = report

    report = st.session_state.get("report")
    if report is not None:
        if report.empty:
            st.warning("Лиц в видео не найдено.")
        else:
            left, right = st.columns([3, 2])
            with left:
                if report.annotated_video and report.annotated_video.exists():
                    st.video(report.annotated_video.read_bytes())
                    st.download_button("Скачать видео с разметкой", report.annotated_video.read_bytes(),
                                       file_name=report.annotated_video.name)
            with right:
                summary = report.summary()
                st.subheader("Кто был в кадре")
                st.dataframe(summary[["Человек", "В кадре, с", "Преобладает", "Ярче всего (кроме нейтр.)"]],
                             hide_index=True, width="stretch")
                st.subheader("Самые эмоциональные моменты")
                st.dataframe(report.peaks().drop(columns="frame"), hide_index=True, width="stretch")

            st.subheader("Эмоции во времени")
            people = summary["Человек"].tolist()
            person = st.selectbox("Человек", people)
            st.plotly_chart(report.timeline_figure(person), width="stretch")

            with st.expander("Распределение эмоций по людям, %"):
                st.dataframe(summary.drop(columns=["Доля преобладающей"]), hide_index=True, width="stretch")
            st.download_button("Скачать события (CSV)", report.df.to_csv(index=False).encode("utf-8"),
                               file_name="events.csv", mime="text/csv")

# ---------------- Фото / камера ----------------
with tab_photo:
    src_kind = st.radio("Источник", ["Загрузить фото", "Снимок с веб-камеры"], horizontal=True)
    img_file = st.file_uploader("Фото", type=["jpg", "jpeg", "png"]) if src_kind == "Загрузить фото" \
        else st.camera_input("Сделайте снимок")
    if img_file:
        img = to_bgr(img_file)
        app.reset()
        # min_hits=1, чтобы одиночный кадр сразу давал результат
        app.tracker.min_hits = 1
        tracks = app.process_frame(img, 0, 0.0)
        st.image(cv2.cvtColor(app.annotate(img, tracks), cv2.COLOR_BGR2RGB), width="stretch")
        for tr in tracks:
            probs = dict(sorted(zip(app.emotion.labels, tr.emotion_probs), key=lambda x: -x[1]))
            st.markdown(f"**#{tr.track_id} · {tr.identity}** (сходство {tr.identity_score:.2f})")
            st.bar_chart({LABELS_RU.get(k, k): float(v) for k, v in probs.items()}, horizontal=True, height=220)
        if not tracks:
            st.info("Лицо не найдено.")

# ---------------- База лиц ----------------
with tab_gallery:
    st.write("В базе хранится только усреднённый эмбеддинг лица (128 чисел), сами фотографии не сохраняются.")
    names = app.gallery.names
    st.write("**В базе:** " + (", ".join(names) if names else "пока никого"))
    with st.form("register", clear_on_submit=True):
        name = st.text_input("Имя")
        photos = st.file_uploader("2–5 фото этого человека (разные ракурсы)", type=["jpg", "jpeg", "png"],
                                  accept_multiple_files=True)
        if st.form_submit_button("Добавить") and name and photos:
            n = app.register(name.strip(), [to_bgr(p) for p in photos])
            st.success(f"{name}: лицо найдено на {n} из {len(photos)} фото") if n else st.error("Лицо не найдено ни на одном фото")
    if names:
        rm = st.selectbox("Удалить из базы", ["—"] + names)
        if rm != "—" and st.button("Удалить"):
            app.gallery.remove(rm)
            app.gallery.save()
            st.rerun()

# ---------------- О модели ----------------
with tab_about:
    c = app.cfg
    st.markdown(f"""
**Конвейер:** детектор лиц → трекер → (распознавание + эмоция) → отчёт

| Этап | Сейчас используется |
|---|---|
| Детекция | `{c['detector']['backend']}` |
| Трекинг | IoU-трекер, max_missed={c['tracker']['max_missed']} |
| Распознавание | SFace, порог {c['recognizer']['threshold']} |
| Эмоции | `{Path(c['emotion']['model']).name}`, классы: {', '.join(LABELS_RU.get(x, x) for x in app.emotion.labels)} |

**Ограничения.** Модель определяет *выражение лица*, а не реальное чувство человека.
Точность падает на маленьких лицах, в профиль и при плохом свете.
Используйте только на видео, где люди согласны на такую обработку.
""")
