"""Отчёт по видео: кто был в кадре, сколько, какие эмоции и когда."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .emotion import LABELS_RU


class VideoReport:
    def __init__(self, records: list[dict], labels: list[str], fps: float,
                 final_identities: dict[int, str] | None = None, annotated_video: Path | None = None):
        self.labels = labels
        self.fps = fps
        self.annotated_video = annotated_video
        self.df = pd.DataFrame(records)
        if not self.df.empty:
            ids = final_identities or {}
            # итоговое имя трека — по голосованию за всё время, а не на конкретном кадре
            self.df["person"] = [
                ids.get(t, i) if ids.get(t, i) != "Unknown" else f"Unknown #{t}"
                for t, i in zip(self.df["track_id"], self.df["identity"])
            ]

    @property
    def empty(self) -> bool:
        return self.df.empty

    def summary(self) -> pd.DataFrame:
        """Одна строка на человека."""
        if self.empty:
            return pd.DataFrame()
        frame_dt = self.df.groupby("person")["frame"].nunique() / self.fps
        rows = []
        for person, g in self.df.groupby("person"):
            shares = g["emotion"].value_counts(normalize=True)
            dominant = shares.index[0]
            non_neutral = shares.drop("neutral", errors="ignore")
            rows.append({
                "Человек": person,
                "Появился, с": round(g["time"].min(), 1),
                "Ушёл, с": round(g["time"].max(), 1),
                "В кадре, с": round(float(frame_dt[person]), 1),
                "Преобладает": LABELS_RU.get(dominant, dominant),
                "Доля преобладающей": f"{shares.iloc[0]:.0%}",
                "Ярче всего (кроме нейтр.)": LABELS_RU.get(non_neutral.index[0], non_neutral.index[0]) if len(non_neutral) else "—",
                **{LABELS_RU.get(lab, lab): round(float(shares.get(lab, 0.0)) * 100, 1) for lab in self.labels},
            })
        return pd.DataFrame(rows).sort_values("В кадре, с", ascending=False).reset_index(drop=True)

    def timeline(self, bin_seconds: float = 1.0) -> pd.DataFrame:
        """Средние вероятности эмоций по интервалам времени для каждого человека."""
        if self.empty:
            return pd.DataFrame()
        cols = [f"p_{lab}" for lab in self.labels]
        df = self.df.assign(t_bin=(self.df["time"] // bin_seconds) * bin_seconds)
        tl = df.groupby(["person", "t_bin"])[cols].mean().reset_index()
        tl.columns = ["person", "time"] + self.labels
        return tl

    def peaks(self, top_k: int = 5) -> pd.DataFrame:
        """Самые эмоциональные моменты: максимум вероятности ненейтральной эмоции."""
        if self.empty:
            return pd.DataFrame()
        emo = [lab for lab in self.labels if lab != "neutral"]
        probs = self.df[[f"p_{lab}" for lab in emo]].to_numpy()
        df = self.df.assign(peak_emotion=[emo[i] for i in probs.argmax(1)], peak_prob=probs.max(1))
        # не более одного пика на человека в одну и ту же секунду
        df = df.assign(sec=df["time"].astype(int)).sort_values("peak_prob", ascending=False)
        df = df.drop_duplicates(["person", "sec"]).head(top_k)
        return pd.DataFrame({
            "Время, с": df["time"].round(1).to_numpy(),
            "Человек": df["person"].to_numpy(),
            "Эмоция": [LABELS_RU.get(e, e) for e in df["peak_emotion"]],
            "Уверенность": [f"{p:.0%}" for p in df["peak_prob"]],
            "frame": df["frame"].to_numpy(),
        })

    def timeline_figure(self, person: str | None = None, bin_seconds: float = 1.0):
        import plotly.express as px

        tl = self.timeline(bin_seconds)
        if person is not None:
            tl = tl[tl["person"] == person]
        long = tl.melt(id_vars=["person", "time"], var_name="emotion", value_name="p")
        long["emotion"] = long["emotion"].map(lambda e: LABELS_RU.get(e, e))
        fig = px.area(long, x="time", y="p", color="emotion", facet_row="person" if person is None else None,
                      labels={"time": "время, с", "p": "вероятность", "emotion": "эмоция"})
        fig.update_layout(height=320 if person else 260 * max(1, tl["person"].nunique()), margin=dict(t=30, b=10))
        return fig

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.empty:
            (out / "summary.json").write_text("[]", encoding="utf-8")
            return out
        self.df.to_csv(out / "events.csv", index=False)
        self.summary().to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
        self.timeline().to_csv(out / "timeline.csv", index=False)
        self.peaks().to_csv(out / "peaks.csv", index=False, encoding="utf-8-sig")
        (out / "summary.json").write_text(
            self.summary().to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
        try:
            self.timeline_figure().write_html(out / "timeline.html", include_plotlyjs="cdn")
        except ImportError:
            pass
        return out
