
import base64
import csv
import hashlib
import io
import json
import os
import random
import re
import secrets
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request

from pathlib import Path

import numpy as np
import onnxruntime as rt
from PIL import Image


# ============================================================
# 1. КОНФИГУРАЦИЯ
# ============================================================

ROOT = Path(__file__).resolve().parent

REFERENCE = ROOT / "Журнал детектора.csv"

IMAGE_DIR = ROOT / "Изображения"

IMAGE_FOLDERS = {
    "real": "Real",
    "fake": "Fake",
}

MODEL_REVISION = "27f622aab35163c439f6b93722e6bba0711fd6ad"

MODEL_SHA256 = (
    "5ff8e82ac798012af4fbb9072a2ce5322d98b7b81dd3861c4b04ad8f8d88f79b"
)

MODEL_URL = (
    "https://huggingface.co/onnx-community/"
    "deepfake_vs_real_image_detection-ONNX/"
    f"resolve/{MODEL_REVISION}/onnx/model_quantized.onnx"
)

MODEL_PATH = (
    Path(tempfile.gettempdir())
    / "shaps-261208-weights.onnx"
)

LABELS = ("real", "fake")

ROW_COUNT = 10
TOTAL_IMAGES = len(LABELS) * ROW_COUNT

IMAGE_SIZE = (224, 224)

JPEG_QUALITY = 50
THRESHOLD = 0.5
FAKE_INDEX = 1

TIMEOUT = 60


# ============================================================
# 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def file_sha256(path):

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def image_sha256(data):

    return hashlib.sha256(data).hexdigest()


def format_percent(value):

    if value is None:
        return "н/д"

    return f"{value * 100:.2f}%"


def safe_div(a, b):

    return a / b if b else None


# ============================================================
# 3. ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model():

    print("\n[2/4] ПОДГОТОВКА МОДЕЛИ")
    print("-" * 60)

    model_valid = (
        MODEL_PATH.is_file()
        and file_sha256(MODEL_PATH) == MODEL_SHA256
    )

    if model_valid:

        print("Локальная модель найдена.")
        print("Проверка пройдена.")

    else:

        if MODEL_PATH.exists():
            print("Локальная модель повреждена.")
        else:
            print("Локальная модель отсутствует.")

        print("Загрузка модели...")

        candidate = None

        try:

            with tempfile.NamedTemporaryFile(
                dir=MODEL_PATH.parent,
                suffix=".onnx",
                delete=False
            ) as tmp:

                candidate = Path(tmp.name)

                with urllib.request.urlopen(
                    MODEL_URL,
                    timeout=TIMEOUT
                ) as response:

                    shutil.copyfileobj(response, tmp)

            digest = file_sha256(candidate)

            if digest != MODEL_SHA256:
                raise ValueError(
                    "Контрольная сумма модели не совпадает с эталоном."
                )

            os.replace(candidate, MODEL_PATH)

        finally:

            if candidate is not None:
                candidate.unlink(missing_ok=True)

        print("Модель успешно загружена.")

    options = rt.SessionOptions()
    options.intra_op_num_threads = 2

    session = rt.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    print("Модель готова к работе.")

    return session


# ============================================================
# 4. ЗАГРУЗКА ЭТАЛОННОГО ЖУРНАЛА
# ============================================================

def load_reference():

    print("\n[1/4] ПРОВЕРКА ЭТАЛОННОГО ЖУРНАЛА")
    print("-" * 60)

    if not REFERENCE.is_file():
        raise FileNotFoundError(
            f"Не найден файл эталона: {REFERENCE}"
        )

    expected = {}

    with REFERENCE.open(
        encoding="utf-8-sig",
        newline=""
    ) as stream:

        reader = csv.DictReader(stream)

        required = {
            "класс",
            "строка",
            "файл",
            "sha256",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "В эталонном CSV отсутствуют обязательные столбцы."
            )

        for row in reader:

            label = (row.get("класс") or "").strip()
            index = (row.get("строка") or "").strip()
            filename = (row.get("файл") or "").strip()
            digest = (row.get("sha256") or "").strip().lower()

            if label not in LABELS:
                raise ValueError(
                    f"Неизвестный класс: {label}"
                )

            key = (label, index)

            if key in expected:
                raise ValueError(
                    f"Повторная запись: {label}, строка {index}"
                )

            if not filename:
                raise ValueError(
                    f"Пустое имя файла: {label}, строка {index}"
                )

            if (
                len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(
                    f"Некорректный SHA-256: {filename}"
                )

            expected[key] = {
                "файл": filename,
                "sha256": digest,
            }

    required_keys = {
        (label, str(i))
        for label in LABELS
        for i in range(ROW_COUNT)
    }

    if set(expected) != required_keys:

        missing = required_keys - set(expected)
        extra = set(expected) - required_keys

        raise ValueError(
            "Состав эталонного журнала не соответствует требованиям.\n"
            f"Отсутствуют: {sorted(missing)}\n"
            f"Лишние: {sorted(extra)}"
        )

    print(f"Записей в эталоне: {len(expected)}")
    print("Структура и контрольные суммы проверены.")

    return expected


# ============================================================
# 5. ПОЛУЧЕНИЕ ДАННЫХ С HUGGING FACE
# ============================================================

def fetch_rows(
    label,
    offset=0,
    length=ROW_COUNT,
    return_metadata=False
):

    dataset = f"34data/140k-real-fake-faces-{label}"

    params = urllib.parse.urlencode({
        "dataset": dataset,
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": length,
    })

    url = (
        "https://datasets-server.huggingface.co/rows?"
        f"{params}"
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Deepfake-Detector/1.0"
        }
    )

    with urllib.request.urlopen(
        request,
        timeout=TIMEOUT
    ) as response:

        payload = json.load(response)

    if "rows" not in payload:

        raise ValueError(
            f"Hugging Face не вернул записи для {dataset}."
        )

    if return_metadata:
        return payload

    return payload["rows"]


# ============================================================
# 6. ДЕКОДИРОВАНИЕ ИЗОБРАЖЕНИЯ
# ============================================================

def decode_hf_image(value):

    if isinstance(value, bytes):
        return value

    if isinstance(value, dict):

        if value.get("src"):

            with urllib.request.urlopen(
                value["src"],
                timeout=TIMEOUT
            ) as response:

                return response.read()

        if value.get("bytes"):

            value = value["bytes"]

    if isinstance(value, str):

        if value.startswith("data:"):
            value = value.split(",", 1)[1]

        if value.startswith(("http://", "https://")):

            with urllib.request.urlopen(
                value,
                timeout=TIMEOUT
            ) as response:

                return response.read()

        return base64.b64decode(value)

    raise ValueError(
        "Неизвестный формат изображения Hugging Face."
    )


# ============================================================
# 7. БЕЗОПАСНОЕ ИМЯ ФАЙЛА
# ============================================================

def safe_filename(filename, index):

    original_name = str(filename).replace("\\", "/")

    name = Path(original_name).name

    name = re.sub(
        r'[<>:"|?*\x00-\x1f]',
        "_",
        name
    ).strip(" .")

    if not name or name in {".", ".."}:

        name = f"image_{index:06d}.jpg"

    return f"{index:06d}_{name}"


# ============================================================
# 8. СОХРАНЕНИЕ ИЗОБРАЖЕНИЯ
# ============================================================

def save_image(raw, destination):

    digest = image_sha256(raw)

    if (
        destination.is_file()
        and file_sha256(destination) == digest
    ):
        return

    candidate = None

    try:

        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            mode="wb",
            suffix=".tmp",
            delete=False
        ) as tmp:

            candidate = Path(tmp.name)
            tmp.write(raw)

        os.replace(candidate, destination)

    finally:

        if candidate is not None:
            candidate.unlink(missing_ok=True)


# ============================================================
# 9. ФИКСИРОВАННАЯ ВЫБОРКА
# ============================================================

def download_images(expected, progress_callback=None):

    print("\n[3/4] ЗАГРУЗКА КОНТРОЛЬНЫХ ИЗОБРАЖЕНИЙ")
    print("-" * 60)

    downloaded = []
    total = 0

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    for label in LABELS:

        folder = IMAGE_DIR / IMAGE_FOLDERS[label]

        folder.mkdir(parents=True, exist_ok=True)

        print(f"\nЗагрузка {label.upper()}...")

        source_rows = fetch_rows(label)

        indexes = [
            row["row_idx"]
            for row in source_rows
        ]

        if indexes != list(range(ROW_COUNT)):
            raise ValueError(
                f"{label}: изменились номера или количество записей."
            )

        used_names = set()

        for row in source_rows:

            index = row["row_idx"]
            filename = row["row"]["filename"]

            raw = decode_hf_image(
                row["row"]["image"]
            )

            digest = image_sha256(raw)

            reference = expected[label, str(index)]

            if (
                filename != reference["файл"]
                or digest != reference["sha256"]
            ):
                raise ValueError(
                    f"{label} № {index}: изображение "
                    "не совпадает с эталоном."
                )

            saved_name = safe_filename(
                filename,
                index
            )

            if saved_name.lower() in used_names:
                raise ValueError(
                    f"Повторное имя файла: {saved_name}"
                )

            used_names.add(saved_name.lower())

            destination = folder / saved_name

            save_image(raw, destination)

            relative_path = destination.relative_to(
                ROOT
            ).as_posix()

            downloaded.append({
                "класс": label,
                "строка": index,
                "файл": filename,
                "sha256": digest,
                "path": destination,
                "локальный файл": relative_path,
            })

            total += 1

            print(
                f"[{total}/{TOTAL_IMAGES}] {saved_name}"
            )

            if progress_callback:

                progress_callback(
                    25 + total / TOTAL_IMAGES * 30,
                    f"Загрузка фотографий: {total}/{TOTAL_IMAGES}"
                )

    if total != TOTAL_IMAGES:
        raise ValueError(
            f"Загружено {total} изображений вместо {TOTAL_IMAGES}."
        )

    print("\nКонтрольная выборка загружена.")

    return downloaded


# ============================================================
# 10. СЛУЧАЙНАЯ ВЫБОРКА
# ============================================================

def download_random_images(seed, progress_callback=None):

    print("\n[3/4] ЗАГРУЗКА СЛУЧАЙНОЙ ВЫБОРКИ")
    print("-" * 60)

    rng = random.Random(seed)

    # Отдельная папка для каждого случайного запуска.

    random_dir = (
        IMAGE_DIR
        / "Случайные"
        / str(seed)
    )

    random_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    downloaded = []
    manifest = []

    dataset_sizes = {}

    total = 0

    print(f"Seed: {seed}")

    for label in LABELS:

        folder = random_dir / IMAGE_FOLDERS[label]

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"\nВыборка {label.upper()}...")

        # Получаем размер набора.

        metadata = fetch_rows(
            label,
            offset=0,
            length=1,
            return_metadata=True
        )

        if metadata.get("partial", False):

            raise ValueError(
                f"Набор {label} возвращён частично. "
                "Нельзя достоверно определить полный размер выборки."
            )

        dataset_size = metadata.get("num_rows_total")

        if dataset_size is None:
            raise ValueError(
                f"Не удалось определить размер набора {label}."
            )

        dataset_size = int(dataset_size)

        if dataset_size < ROW_COUNT:
            raise ValueError(
                f"В наборе {label} недостаточно изображений."
            )

        dataset_sizes[label] = dataset_size

        # Случайные уникальные номера строк.

        indexes = sorted(
            rng.sample(
                range(dataset_size),
                ROW_COUNT
            )
        )

        print(f"Доступно изображений: {dataset_size}")
        print(f"Выбранные строки: {indexes}")

        for index in indexes:

            source_rows = fetch_rows(
                label,
                offset=index,
                length=1
            )

            if len(source_rows) != 1:
                raise ValueError(
                    f"Не удалось получить {label}, строка {index}."
                )

            row = source_rows[0]

            if row["row_idx"] != index:
                raise ValueError(
                    f"Получена неправильная строка: {index}"
                )

            row_data = row["row"]

            image_value = row_data["image"]

            filename = row_data.get("filename")

            if not filename and isinstance(image_value, dict):

                filename = image_value.get("path")

            if not filename:

                filename = f"image_{index:06d}.jpg"

            raw = decode_hf_image(image_value)

            digest = image_sha256(raw)

            saved_name = safe_filename(
                filename,
                index
            )

            destination = folder / saved_name

            save_image(raw, destination)

            relative_path = destination.relative_to(
                ROOT
            ).as_posix()

            item = {
                "класс": label,
                "строка": index,
                "файл": str(filename),
                "sha256": digest,
                "path": destination,
                "локальный файл": relative_path,
            }

            downloaded.append(item)

            manifest.append({
                "класс": label,
                "строка": index,
                "файл": str(filename),
                "sha256": digest,
                "локальный файл": relative_path,
            })

            total += 1

            print(
                f"[{total}/{TOTAL_IMAGES}] {saved_name}"
            )

            if progress_callback:

                progress_callback(
                    25 + total / TOTAL_IMAGES * 30,
                    f"Загрузка случайных фотографий: "
                    f"{total}/{TOTAL_IMAGES}"
                )

    # Сохранение манифеста.

    manifest_path = random_dir / "выборка.json"

    with manifest_path.open(
        "w",
        encoding="utf-8"
    ) as stream:

        json.dump(
            {
                "seed": seed,
                "количество": TOTAL_IMAGES,
                "размеры_наборов": dataset_sizes,
                "качество_jpeg": JPEG_QUALITY,
                "порог": THRESHOLD,
                "изображения": manifest,
            },
            stream,
            ensure_ascii=False,
            indent=4
        )

    print("\nСлучайная выборка готова.")
    print(f"Seed: {seed}")
    print(f"Манифест: {manifest_path}")

    return downloaded


# ============================================================
# 11. КЛАССИФИКАЦИЯ
# ============================================================

def classify(session, image):

    rgb = image.convert("RGB").resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    tensor = (
        np.asarray(rgb, dtype=np.float32) / 127.5 - 1
    ).transpose(2, 0, 1)[None]

    input_name = session.get_inputs()[0].name

    output = session.run(
        None,
        {input_name: tensor}
    )[0]

    logits = np.asarray(
        output,
        dtype=np.float64
    ).reshape(-1)

    if logits.size != 2:
        raise ValueError(
            f"Неожиданная форма выхода модели: {output.shape}"
        )

    if not np.all(np.isfinite(logits)):
        raise ValueError(
            "Модель вернула некорректные значения."
        )

    scores = np.exp(logits - logits.max())

    probabilities = scores / scores.sum()

    return float(probabilities[FAKE_INDEX])


def get_answer(score):

    return "fake" if score >= THRESHOLD else "real"


# ============================================================
# 12. ПРОВЕРКА ИЗОБРАЖЕНИЙ
# ============================================================

def evaluate(
    session,
    downloaded,
    progress_callback=None,
    result_callback=None
):

    print("\n[4/4] ПРОВЕРКА ИЗОБРАЖЕНИЙ")
    print("-" * 60)

    results = []

    for item in downloaded:

        label = item["класс"]
        index = item["строка"]
        filename = item["файл"]
        path = item["path"]
        digest = item["sha256"]

        if not path.is_file():
            raise FileNotFoundError(
                f"Изображение не найдено: {path}"
            )

        raw = path.read_bytes()

        if image_sha256(raw) != digest:
            raise ValueError(
                f"{label} № {index}: повреждён локальный файл."
            )

        # Оригинал

        with Image.open(io.BytesIO(raw)) as opened:
            image = opened.convert("RGB")

        original_score = classify(
            session,
            image
        )

        # JPEG-копия

        with io.BytesIO() as buffer:

            image.save(
                buffer,
                format="JPEG",
                quality=JPEG_QUALITY
            )

            jpeg_data = buffer.getvalue()

        with Image.open(io.BytesIO(jpeg_data)) as jpeg:
            jpeg_image = jpeg.convert("RGB")

        jpeg_score = classify(
            session,
            jpeg_image
        )

        original_answer = get_answer(original_score)
        jpeg_answer = get_answer(jpeg_score)

        result = {
            "класс": label,
            "строка": index,
            "файл": filename,
            "локальный файл": item["локальный файл"],
            "sha256": digest,
            "оценка": round(original_score, 6),
            "оценка JPEG": round(jpeg_score, 6),
            "ответ": original_answer,
            "ответ JPEG": jpeg_answer,
        }

        results.append(result)

        position = len(results)

        print(
            f"\n[{position:02d}/{TOTAL_IMAGES}] {filename}"
        )

        print(
            f"  На самом деле: {label.upper()}"
        )

        print(
            f"  Оригинал: {original_answer.upper()} "
            f"({original_score * 100:.2f}%)"
        )

        print(
            f"  JPEG: {jpeg_answer.upper()} "
            f"({jpeg_score * 100:.2f}%)"
        )

        if original_answer != jpeg_answer:

            print(
                "  Ответ изменился после JPEG-сжатия!"
            )

        if progress_callback:

            progress_callback(
                55 + position / TOTAL_IMAGES * 40,
                f"Проверка фотографий: {position}/{TOTAL_IMAGES}"
            )

        # Передаём результат интерфейсу.

        if result_callback:
            result_callback(result)

    print("\nПроверка всех изображений завершена.")

    return results


# ============================================================
# 13. АНАЛИЗ МЕТРИК
# ============================================================

def report_variant(rows, score_column, answer_column, title):

    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)

    total = len(rows)

    tn = sum(
        r["класс"] == "real"
        and r[answer_column] == "real"
        for r in rows
    )

    fp = sum(
        r["класс"] == "real"
        and r[answer_column] == "fake"
        for r in rows
    )

    fn = sum(
        r["класс"] == "fake"
        and r[answer_column] == "real"
        for r in rows
    )

    tp = sum(
        r["класс"] == "fake"
        and r[answer_column] == "fake"
        for r in rows
    )

    correct = tp + tn

    accuracy = safe_div(correct, total)

    precision = safe_div(tp, tp + fp)

    recall = safe_div(tp, tp + fn)

    f1 = (
        safe_div(
            2 * precision * recall,
            precision + recall
        )
        if precision is not None and recall is not None
        else None
    )

    specificity = safe_div(tn, tn + fp)

    balanced_accuracy = (
        (specificity + recall) / 2
        if specificity is not None and recall is not None
        else None
    )

    print("\nОБЩАЯ СТАТИСТИКА:")

    print(f"  Всего фотографий: {total}")
    print(f"  Правильных ответов: {correct}")
    print(f"  Ошибок: {total - correct}")

    print(f"  Accuracy: {format_percent(accuracy)}")

    print(
        f"  Balanced Accuracy: "
        f"{format_percent(balanced_accuracy)}"
    )

    print(f"  Precision (Fake): {format_percent(precision)}")
    print(f"  Recall (Fake): {format_percent(recall)}")
    print(f"  F1-score (Fake): {format_percent(f1)}")

    print("\nМАТРИЦА ОШИБОК:")

    print("  Истинный класс | Ответ REAL | Ответ FAKE")
    print(f"  REAL           | {tn:^10} | {fp:^10}")
    print(f"  FAKE           | {fn:^10} | {tp:^10}")

    print("\nАНАЛИЗ ПО КЛАССАМ:")

    for label in LABELS:

        subset = [
            r for r in rows
            if r["класс"] == label
        ]

        class_correct = sum(
            r[answer_column] == label
            for r in subset
        )

        mean_score = float(
            np.mean([
                r[score_column]
                for r in subset
            ])
        )

        print(f"\n  {label.upper()}:")

        print(
            f"    Правильно: {class_correct}/{len(subset)}"
        )

        print(
            f"    Средняя оценка Fake: {mean_score:.4f}"
        )

    print("\nТИПЫ ОШИБОК:")

    print(f"  Ложные тревоги: {fp}")
    print(f"  Пропуски подделок: {fn}")


# ============================================================
# 14. АНАЛИЗ JPEG-СЖАТИЯ
# ============================================================

def report_jpeg_effect(rows):

    print(f"\n{'=' * 60}")
    print("ВЛИЯНИЕ JPEG-СЖАТИЯ")
    print("=" * 60)

    changes = [
        r for r in rows
        if r["ответ"] != r["ответ JPEG"]
    ]

    differences = [
        r["оценка JPEG"] - r["оценка"]
        for r in rows
    ]

    mean_difference = float(
        np.mean(differences)
    )

    mean_absolute = float(
        np.mean(np.abs(differences))
    )

    max_absolute = max(
        abs(x) for x in differences
    )

    increased = sum(x > 0 for x in differences)
    decreased = sum(x < 0 for x in differences)
    unchanged = sum(x == 0 for x in differences)

    print(f"\nВсего фотографий: {len(rows)}")

    print(f"Изменилась классификация: {len(changes)}")

    print(
        f"Не изменилась классификация: "
        f"{len(rows) - len(changes)}"
    )

    print("\nИЗМЕНЕНИЕ ОЦЕНКИ FAKE:")

    print(
        f"  Среднее изменение: "
        f"{mean_difference * 100:+.2f} п.п."
    )

    print(
        f"  Среднее абсолютное изменение: "
        f"{mean_absolute * 100:.2f} п.п."
    )

    print(
        f"  Максимальное изменение: "
        f"{max_absolute * 100:.2f} п.п."
    )

    print(f"  Оценка увеличилась: {increased}")
    print(f"  Оценка уменьшилась: {decreased}")
    print(f"  Оценка не изменилась: {unchanged}")

    if changes:

        print("\nИЗОБРАЖЕНИЯ С ИЗМЕНИВШИМСЯ ОТВЕТОМ:")

        for r in changes:

            print(
                f"  {r['файл']}: "
                f"{r['ответ'].upper()} -> "
                f"{r['ответ JPEG'].upper()}"
            )

    else:

        print(
            "\nИзменений классификации нет."
        )


# ============================================================
# 15. ГЛАВНАЯ ФУНКЦИЯ
# ============================================================

def main(
    progress_callback=None,
    result_callback=None,
    random_mode=False,
    seed=None
):

    def progress(value, message):

        if progress_callback:
            progress_callback(value, message)

    print("=" * 60)
    print("ПОВТОРНАЯ ПРОВЕРКА ДЕТЕКТОРА")
    print("=" * 60)

    # --------------------------------------------------------
    # Выбор режима
    # --------------------------------------------------------

    if random_mode:

        # Можно указать seed вручную для повторения выборки.

        if seed is None:
            seed = secrets.randbits(32)

        print("\nРЕЖИМ: СЛУЧАЙНАЯ ПРОВЕРКА")
        print(f"Seed: {seed}")

        expected = None

    else:

        print("\nРЕЖИМ: КОНТРОЛЬНАЯ ПРОВЕРКА")

        expected = load_reference()

    # --------------------------------------------------------
    # Загрузка модели
    # --------------------------------------------------------

    progress(
        5,
        "Подготовка модели..."
    )

    session = load_model()

    # --------------------------------------------------------
    # Загрузка фотографий
    # --------------------------------------------------------

    progress(
        25,
        "Загрузка фотографий..."
    )

    if random_mode:

        downloaded = download_random_images(
            seed,
            progress_callback
        )

    else:

        downloaded = download_images(
            expected,
            progress_callback
        )

    # --------------------------------------------------------
    # Проверка фотографий
    # --------------------------------------------------------

    progress(
        55,
        "Анализ фотографий..."
    )

    rows = evaluate(
        session,
        downloaded,
        progress_callback=progress_callback,
        result_callback=result_callback
    )

    # --------------------------------------------------------
    # Анализ результатов
    # --------------------------------------------------------

    progress(
        96,
        "Расчёт результатов..."
    )

    report_variant(
        rows,
        score_column="оценка",
        answer_column="ответ",
        title="РЕЗУЛЬТАТЫ: ОРИГИНАЛЬНЫЕ ИЗОБРАЖЕНИЯ"
    )

    report_variant(
        rows,
        score_column="оценка JPEG",
        answer_column="ответ JPEG",
        title="РЕЗУЛЬТАТЫ: JPEG-СЖАТИЕ"
    )

    report_jpeg_effect(rows)

    print("\n" + "=" * 60)
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
    print("=" * 60)

    progress(
        99,
        "Завершение эксперимента..."
    )

    return rows


# ============================================================
# 16. ЗАПУСК БЕЗ ИНТЕРФЕЙСА
# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\nПроверка прервана пользователем.")
        raise SystemExit(130)

    except Exception as error:

        print(
            f"\nОШИБКА: {type(error).__name__}: {error}",
            file=sys.stderr
        )

        raise
