# 🎭 EmoTrace

**Кто был в кадре и какие эмоции выражал.** Загружаете запись встречи, лекции или интервью и получаете:

- видео с разметкой: рамка, имя (или `Unknown #id`) и эмоция для каждого лица;
- таблицу участников: сколько времени человек был в кадре и какая эмоция у него преобладала;
- график эмоций во времени отдельно для каждого человека;
- самые эмоциональные моменты видео с таймкодами.

Всё работает на CPU. Обучение моделей вынесено в Colab или Kaggle (T4).

> 📸 *Здесь будет скриншот или GIF интерфейса*

## Как это работает

```
кадр ─► детектор лиц ─► трекер ─┬─► распознавание (кто?)  ─┐
        YuNet / YOLO26n   IoU    │   SFace + база эмбеддингов ├─► лог событий ─► отчёт
                                 └─► эмоция (что выражает?)  ─┘
                                     EfficientNet-B0 / HSEmotion, сглаживание EMA по треку
```

| Этап | Модель | Почему так |
|---|---|---|
| Детекция | **YOLO26n**, дообученная на WIDER FACE (готовая YuNet — бейзлайн) | YOLO26 работает без NMS и быстрее на CPU |
| Трекинг | Свой IoU-трекер | Лица двигаются плавно, тяжёлый ByteTrack здесь не нужен |
| Распознавание | SFace (подход ArcFace, эмбеддинг 128-d, косинусная близость) | Работает через OpenCV, без сборки insightface на Windows |
| Эмоции | **EfficientNet-B0**, дообученная на FER2013; сравнение с YOLO26n-cls и HSEmotion | Классификатор на вырезанном лице точнее, чем эмоции «внутри» детектора |

Ключевые инженерные решения:
- **Эмоции сглаживаются по треку (EMA)**, поэтому подписи не скачут от кадра к кадру.
- **Имя определяется голосованием** по скользящему среднему эмбеддингов трека, а не по одному кадру.
- **Тяжёлые модели запускаются не на каждом кадре**: эмбеддинг считается раз в 5 кадров, эмоция раз в 2, а трекер переносит результат между ними.
- **Приватность**: в базе лиц хранится только усреднённый эмбеддинг, сами фотографии не сохраняются.

## Результаты

| Модель эмоций | Данные | Test accuracy | Macro-F1 |
|---|---|---|---|
| EfficientNet-B0 (наша) | FER2013 | _после обучения_ | _после обучения_ |
| YOLO26n-cls (бейзлайн) | FER2013 | _после обучения_ | — |

| Детектор лиц | WIDER FACE val mAP50 | FPS на CPU |
|---|---|---|
| YuNet (готовая) | — | _замер_ |
| YOLO26n-face (наша) | _после обучения_ | _замер_ |

## Запуск

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py           # YuNet, SFace, HSEmotion → weights/
streamlit run app.py
```

Из командной строки:

```bash
python scripts/register_face.py "Айдана" photos/a1.jpg photos/a2.jpg   # добавить человека в базу
python scripts/analyze_video.py meeting.mp4 --out outputs/meeting      # отчёт: CSV, JSON, HTML-график, видео
python scripts/analyze_video.py 0 --seconds 20                          # веб-камера
```

## Обучение (Colab / Kaggle, T4)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Derzagan/EmoTrace/blob/main/notebooks/train_colab.ipynb) — откройте ноутбук в Colab и запускайте ячейки по порядку:

1. **Эмоции:** `scripts/train_emotion.py`, EfficientNet-B0 на FER2013. На выходе ONNX-модель, `metrics.json` и матрица ошибок.
2. **Бейзлайн:** YOLO26n-cls на тех же данных.
3. **Детектор:** `scripts/prepare_widerface.py` и `scripts/train_face_detector.py`, YOLO26n на WIDER FACE.

Обученные веса положите в `weights/` и переключите их в [`configs/default.yaml`](configs/default.yaml).

## Структура

```
emotrace/        пакет: detector, tracker, recognizer, emotion, pipeline, report
scripts/         CLI: анализ видео, регистрация лиц, скачивание моделей, обучение
notebooks/       Colab/Kaggle-ноутбук обучения
configs/         настройки (пороги, модели, частота обработки)
app.py           Streamlit-интерфейс
```

## Ограничения и этика

- Модель определяет **выражение лица**, а не реальное чувство: улыбка не всегда означает радость.
- FER2013 несбалансирован (класс «отвращение» составляет около 1.5% данных) и содержит шумную разметку, поэтому редкие эмоции распознаются хуже. Это видно по матрице ошибок.
- Датасеты эмоций известны перекосами по возрасту и этническому составу, на некоторых группах людей модель может ошибаться чаще.
- Распознавание лиц — чувствительные биометрические данные. Обрабатывайте видео только с согласия людей в кадре.

## Модели и данные

- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) из OpenCV Zoo
- [HSEmotion](https://github.com/av-savchenko/face-emotion-recognition) (A. Savchenko)
- [Ultralytics YOLO26](https://docs.ultralytics.com/)
- FER2013, WIDER FACE
