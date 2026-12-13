
import contextlib
import queue
import threading
import tkinter as tk

from tkinter import ttk
from collections import deque

from PIL import Image, ImageTk, ImageOps

import detector


# ============================================================
# 1. ПЕРЕХВАТ ВЫВОДА
# ============================================================

class QueueWriter:

    def __init__(self, events):
        self.events = events
        self.buffer = ""

    def write(self, text):

        self.buffer += text

        while "\n" in self.buffer:

            line, self.buffer = self.buffer.split("\n", 1)
            self.events.put(("log", line))

        return len(text)

    def flush(self):

        if self.buffer.strip():
            self.events.put(("log", self.buffer))

        self.buffer = ""


# ============================================================
# 2. ПРИЛОЖЕНИЕ
# ============================================================

class DetectorApp:

    def __init__(self, root):

        self.root = root

        self.root.title("Deepfake Detector")
        self.root.geometry("1100x850")
        self.root.minsize(900, 700)

        self.root.configure(bg="#f4f4f2")

        self.events = queue.Queue()

        self.running = False
        self.random_mode = False

        self.log_lines = []

        self.log_window = None
        self.log_output = None

        # Состояние визуализации

        self.pending_images = deque()
        self.final_rows = []

        self.scanning = False
        self.next_scan_scheduled = False

        self.worker_finished = False
        self.worker_error = None

        self.visualization_started = False

        self.current_row = None
        self.current_photo = None

        self.scan_line = None
        self.scan_y = 0
        self.scan_bounds = None

        self.displayed_count = 0

        self.create_interface()

        self.root.after(
            50,
            self.process_events
        )

    # ========================================================
    # 3. ИНТЕРФЕЙС
    # ========================================================

    def create_interface(self):

        main = tk.Frame(
            self.root,
            bg="#f4f4f2"
        )

        main.pack(
            fill="both",
            expand=True,
            padx=22,
            pady=17
        )

        # Заголовок

        tk.Label(
            main,
            text="Deepfake Detector",
            font=("Segoe UI", 20, "bold"),
            fg="#26313d",
            bg="#f4f4f2"
        ).pack(anchor="w")

        tk.Label(
            main,
            text="Проверка подлинности изображений",
            font=("Segoe UI", 9),
            fg="#737d88",
            bg="#f4f4f2"
        ).pack(
            anchor="w",
            pady=(3, 0)
        )

        ttk.Separator(
            main,
            orient="horizontal"
        ).pack(
            fill="x",
            pady=14
        )

        # ----------------------------------------------------
        # ПРОГРЕСС
        # ----------------------------------------------------

        progress_header = tk.Frame(
            main,
            bg="#f4f4f2"
        )

        progress_header.pack(fill="x")

        self.status = tk.Label(
            progress_header,
            text="Ожидание запуска",
            font=("Segoe UI", 9),
            fg="#4f5964",
            bg="#f4f4f2"
        )

        self.status.pack(side="left")

        self.percent = tk.Label(
            progress_header,
            text="0%",
            font=("Segoe UI", 9, "bold"),
            fg="#26313d",
            bg="#f4f4f2"
        )

        self.percent.pack(side="right")

        # Зелёный прогресс-бар

        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure(
            "Green.Horizontal.TProgressbar",
            troughcolor="#dddddd",
            background="#27834d",
            thickness=20,
            bordercolor="#dddddd",
            lightcolor="#27834d",
            darkcolor="#27834d"
        )

        self.progress = ttk.Progressbar(
            main,
            maximum=100,
            mode="determinate",
            style="Green.Horizontal.TProgressbar"
        )

        self.progress.pack(
            fill="x",
            pady=(8, 12)
        )

        # ----------------------------------------------------
        # КНОПКИ
        # ----------------------------------------------------

        controls = tk.Frame(
            main,
            bg="#f4f4f2"
        )

        controls.pack(
            fill="x",
            pady=(0, 13)
        )

        self.start_button = ttk.Button(
            controls,
            text="Контрольная проверка",
            command=lambda: self.start(False)
        )

        self.start_button.pack(
            side="left"
        )

        self.random_button = ttk.Button(
            controls,
            text="Случайная проверка",
            command=lambda: self.start(True)
        )

        self.random_button.pack(
            side="left",
            padx=8
        )

        ttk.Button(
            controls,
            text="Вывод программы",
            command=self.open_logs
        ).pack(
            side="left"
        )

        # ----------------------------------------------------
        # ПАНЕЛЬ СКАНИРОВАНИЯ
        # ----------------------------------------------------

        scan_panel = tk.LabelFrame(
            main,
            text="Распознавание изображения",
            bg="#f4f4f2",
            fg="#34404c",
            font=("Segoe UI", 10, "bold"),
            padx=12,
            pady=12
        )

        scan_panel.pack(
            fill="x",
            pady=(0, 17)
        )

        scan_content = tk.Frame(
            scan_panel,
            bg="#f4f4f2"
        )

        scan_content.pack(fill="x")

        # ----------------------------------------------------
        # ФОТОГРАФИЯ
        # ----------------------------------------------------

        self.canvas = tk.Canvas(
            scan_content,
            width=550,
            height=285,
            bg="#eeeeeb",
            highlightthickness=1,
            highlightbackground="#d7d9d5"
        )

        self.canvas.pack(
            side="left",
            padx=(0, 20)
        )

        self.canvas.create_text(
            275,
            142,
            text="Здесь появится фотография",
            fill="#777777",
            font=("Segoe UI", 11)
        )

        # ----------------------------------------------------
        # РЕЗУЛЬТАТЫ
        # ----------------------------------------------------

        info = tk.Frame(
            scan_content,
            bg="#f4f4f2"
        )

        info.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.image_counter = tk.Label(
            info,
            text="Фотография 0 / 20",
            font=("Segoe UI", 9),
            fg="#737d88",
            bg="#f4f4f2"
        )

        self.image_counter.pack(
            anchor="w",
            pady=(5, 15)
        )

        self.image_name = tk.Label(
            info,
            text="Ожидание проверки",
            font=("Segoe UI", 9),
            fg="#424b55",
            bg="#f4f4f2",
            wraplength=320,
            justify="left"
        )

        self.image_name.pack(
            anchor="w",
            pady=(0, 15)
        )

        self.verdict = tk.Label(
            info,
            text="ОЖИДАНИЕ",
            font=("Segoe UI", 23, "bold"),
            fg="#777777",
            bg="#f4f4f2"
        )

        self.verdict.pack(
            anchor="w",
            pady=(5, 15)
        )

        ttk.Separator(
            info,
            orient="horizontal"
        ).pack(
            fill="x",
            pady=(0, 12)
        )

        # Истинный класс

        tk.Label(
            info,
            text="На самом деле:",
            font=("Segoe UI", 9),
            fg="#737d88",
            bg="#f4f4f2"
        ).pack(anchor="w")

        self.true_value = tk.Label(
            info,
            text="—",
            font=("Segoe UI", 11, "bold"),
            fg="#26313d",
            bg="#f4f4f2"
        )

        self.true_value.pack(
            anchor="w",
            pady=(2, 10)
        )

        # Ответ нейросети

        tk.Label(
            info,
            text="Ответ нейросети:",
            font=("Segoe UI", 9),
            fg="#737d88",
            bg="#f4f4f2"
        ).pack(anchor="w")

        self.original_value = tk.Label(
            info,
            text="—",
            font=("Segoe UI", 11, "bold"),
            fg="#26313d",
            bg="#f4f4f2"
        )

        self.original_value.pack(
            anchor="w",
            pady=(2, 10)
        )

        # JPEG

        tk.Label(
            info,
            text="После JPEG-сжатия:",
            font=("Segoe UI", 9),
            fg="#737d88",
            bg="#f4f4f2"
        ).pack(anchor="w")

        self.jpeg_value = tk.Label(
            info,
            text="—",
            font=("Segoe UI", 11, "bold"),
            fg="#26313d",
            bg="#f4f4f2"
        )

        self.jpeg_value.pack(
            anchor="w",
            pady=(2, 5)
        )

        self.change_label = tk.Label(
            info,
            text="",
            font=("Segoe UI", 9),
            fg="#a36a16",
            bg="#f4f4f2"
        )

        self.change_label.pack(
            anchor="w",
            pady=(8, 0)
        )

        # ----------------------------------------------------
        # ТАБЛИЦА
        # ----------------------------------------------------

        table_header = tk.Frame(
            main,
            bg="#f4f4f2"
        )

        table_header.pack(
            fill="x",
            pady=(0, 8)
        )

        tk.Label(
            table_header,
            text="Результаты проверки",
            font=("Segoe UI", 12, "bold"),
            fg="#26313d",
            bg="#f4f4f2"
        ).pack(side="left")

        self.count_label = tk.Label(
            table_header,
            text="0 изображений",
            font=("Segoe UI", 9),
            fg="#737d88",
            bg="#f4f4f2"
        )

        self.count_label.pack(side="right")

        table_frame = tk.Frame(
            main,
            bg="white",
            highlightthickness=1,
            highlightbackground="#dcdfe3"
        )

        table_frame.pack(
            fill="both",
            expand=True
        )

        columns = (
            "number",
            "label",
            "original",
            "original_score",
            "jpeg",
            "jpeg_score",
            "result"
        )

        self.tree = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            selectmode="browse"
        )

        headings = {
            "number": "№",
            "label": "На самом деле",
            "original": "Исходное фото",
            "original_score": "Оценка, %",
            "jpeg": "После сжатия",
            "jpeg_score": "Оценка, %",
            "result": "Результат"
        }

        widths = {
            "number": 40,
            "label": 115,
            "original": 115,
            "original_score": 90,
            "jpeg": 115,
            "jpeg_score": 90,
            "result": 155
        }

        for column in columns:

            self.tree.heading(
                column,
                text=headings[column]
            )

            self.tree.column(
                column,
                width=widths[column],
                anchor="center"
            )

        scrollbar = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.tree.yview
        )

        self.tree.configure(
            yscrollcommand=scrollbar.set
        )

        self.tree.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        # Цвета результатов

        self.tree.tag_configure(
            "correct",
            foreground="#26734d"
        )

        self.tree.tag_configure(
            "error",
            foreground="#b44343"
        )

        self.tree.tag_configure(
            "changed",
            foreground="#a36a16"
        )

        # Итоговая сводка

        self.summary = tk.StringVar(
            value="После проверки здесь появится итоговый результат."
        )

        tk.Label(
            main,
            textvariable=self.summary,
            font=("Segoe UI", 9),
            fg="#59636e",
            bg="#f4f4f2",
            anchor="w"
        ).pack(
            fill="x",
            pady=(10, 0)
        )

    # ========================================================
    # 4. ПРОГРЕСС
    # ========================================================

    def update_scan_progress(self, fraction):

        fraction = max(
            0.0,
            min(1.0, fraction)
        )

        value = (
            self.displayed_count + fraction
        ) / detector.TOTAL_IMAGES * 100

        self.progress["value"] = value

        self.percent.configure(
            text=f"{value:.0f}%"
        )

    # ========================================================
    # 5. ЗАПУСК ПРОВЕРКИ
    # ========================================================

    def start(self, random_mode=False):

        if self.running:
            return

        self.running = True
        self.random_mode = random_mode

        self.log_lines.clear()
        self.pending_images.clear()
        self.final_rows = []

        self.scanning = False
        self.next_scan_scheduled = False

        self.worker_finished = False
        self.worker_error = None

        self.visualization_started = False

        self.displayed_count = 0

        self.current_row = None
        self.current_photo = None
        self.scan_line = None
        self.scan_bounds = None

        self.start_button.configure(
            state="disabled"
        )

        self.random_button.configure(
            state="disabled"
        )

        self.progress["value"] = 0
        self.percent.configure(text="0%")

        self.status.configure(
            text="Подготовка эксперимента..."
        )

        self.image_counter.configure(
            text="Фотография 0 / 20"
        )

        self.image_name.configure(
            text="Ожидание проверки"
        )

        self.verdict.configure(
            text="ОЖИДАНИЕ",
            fg="#777777"
        )

        self.true_value.configure(
            text="—",
            fg="#26313d"
        )

        self.original_value.configure(
            text="—",
            fg="#26313d"
        )

        self.jpeg_value.configure(
            text="—",
            fg="#26313d"
        )

        self.change_label.configure(text="")

        self.count_label.configure(
            text="0 изображений"
        )

        self.summary.set(
            "Идёт обработка фотографий..."
        )

        self.canvas.delete("all")

        self.canvas.create_text(
            275,
            142,
            text="Ожидание фотографии",
            fill="#777777",
            font=("Segoe UI", 11)
        )

        for item in self.tree.get_children():
            self.tree.delete(item)

        threading.Thread(
            target=self.run_detector,
            daemon=True
        ).start()

    # ========================================================
    # 6. ВЫПОЛНЕНИЕ ДЕТЕКТОРА
    # ========================================================

    def progress_callback(self, value, message):

        # Пока загружается модель и фотографии,
        # процент не изменяем.

        self.events.put(
            ("status", message)
        )

    def result_callback(self, result):

        self.events.put(
            ("image", result)
        )

    def run_detector(self):

        writer = QueueWriter(self.events)

        try:

            with contextlib.redirect_stdout(writer):
                with contextlib.redirect_stderr(writer):

                    rows = detector.main(
                        progress_callback=self.progress_callback,
                        result_callback=self.result_callback,
                        random_mode=self.random_mode
                    )

            writer.flush()

            self.events.put(
                ("done", rows)
            )

        except Exception as error:

            writer.flush()

            self.events.put(
                (
                    "error",
                    f"{type(error).__name__}: {error}"
                )
            )

    # ========================================================
    # 7. ОБРАБОТКА СОБЫТИЙ
    # ========================================================

    def process_events(self):

        try:

            while True:

                event = self.events.get_nowait()

                event_type = event[0]

                if event_type == "log":

                    self.add_log(event[1])

                elif event_type == "status":

                    if not self.visualization_started:

                        self.status.configure(
                            text=event[1]
                        )

                elif event_type == "image":

                    self.visualization_started = True

                    self.pending_images.append(
                        event[1]
                    )

                elif event_type == "done":

                    self.final_rows = event[1]
                    self.worker_finished = True

                elif event_type == "error":

                    self.worker_error = event[1]
                    self.worker_finished = True

                    self.add_log(
                        "ОШИБКА: " + event[1]
                    )

        except queue.Empty:
            pass

        self.start_next_scan()
        self.check_completion()

        self.root.after(
            50,
            self.process_events
        )

    # ========================================================
    # 8. ЗАГРУЗКА ФОТОГРАФИИ
    # ========================================================

    def show_image(self, row):

        path = detector.ROOT / row["локальный файл"]

        self.canvas.delete("all")
        self.canvas.update_idletasks()

        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        try:

            with Image.open(path) as opened:

                image = opened.convert("RGB")

            image = ImageOps.contain(
                image,
                (
                    canvas_width - 20,
                    canvas_height - 20
                ),
                Image.Resampling.LANCZOS
            )

            self.current_photo = ImageTk.PhotoImage(image)

            x = (canvas_width - image.width) // 2
            y = (canvas_height - image.height) // 2

            self.canvas.create_image(
                x,
                y,
                image=self.current_photo,
                anchor="nw"
            )

            self.scan_bounds = (
                x,
                y,
                image.width,
                image.height
            )

            self.scan_y = y
            self.scan_line = None

            return True

        except Exception as error:

            self.canvas.create_text(
                canvas_width // 2,
                canvas_height // 2,
                text=f"Не удалось открыть изображение\n{error}",
                fill="#555555",
                font=("Segoe UI", 10)
            )

            self.scan_bounds = None

            self.add_log(
                f"Ошибка отображения фотографии: {error}"
            )

            return False

    # ========================================================
    # 9. ЗАПУСК СКАНИРОВАНИЯ
    # ========================================================

    def start_next_scan(self):

        if self.scanning:
            return

        if self.next_scan_scheduled:
            return

        if not self.pending_images:
            return

        row = self.pending_images.popleft()

        self.current_row = row
        self.scanning = True

        position = self.displayed_count + 1

        self.update_scan_progress(0)

        self.image_counter.configure(
            text=f"Фотография {position} / {detector.TOTAL_IMAGES}"
        )

        self.image_name.configure(
            text=row["файл"]
        )

        self.status.configure(
            text=(
                f"Анализ фотографии: "
                f"{position}/{detector.TOTAL_IMAGES}"
            )
        )

        self.verdict.configure(
            text="АНАЛИЗ...",
            fg="#555555"
        )

        self.true_value.configure(
            text=self.translate(row["класс"]),
            fg="#26313d"
        )

        self.original_value.configure(
            text="Распознавание...",
            fg="#26313d"
        )

        self.jpeg_value.configure(
            text="Ожидание...",
            fg="#26313d"
        )

        self.change_label.configure(
            text=""
        )

        self.show_image(row)

        if self.scan_bounds is not None:

            self.root.after(
                30,
                self.animate_scan
            )

        else:

            self.root.after(
                200,
                self.complete_scan
            )

    # ========================================================
    # 10. АНИМАЦИЯ КРАСНОЙ ЛИНИИ
    # ========================================================

    def animate_scan(self):

        if not self.scanning:
            return

        if self.scan_bounds is None:
            self.complete_scan()
            return

        x, y, width, height = self.scan_bounds

        if self.scan_y >= y + height:

            self.update_scan_progress(1.0)

            self.complete_scan()
            return

        if self.scan_line is not None:

            self.canvas.delete(
                self.scan_line
            )

        # Красная сканирующая линия

        self.scan_line = self.canvas.create_line(
            x,
            self.scan_y,
            x + width,
            self.scan_y,
            fill="#d32f2f",
            width=4
        )

        # Движение сверху вниз

        self.scan_y += max(
            3,
            height // 45
        )

        # Одновременное заполнение зелёного прогресс-бара

        fraction = min(
            1.0,
            (self.scan_y - y) / height
        )

        self.update_scan_progress(fraction)

        self.root.after(
            20,
            self.animate_scan
        )

    # ========================================================
    # 11. ПОКАЗ РЕЗУЛЬТАТА
    # ========================================================

    def translate(self, value):

        return {
            "real": "Настоящее",
            "fake": "Подделка"
        }.get(value, value)

    def complete_scan(self):

        if not self.scanning:
            return

        row = self.current_row

        label = row["класс"]

        original = row["ответ"]
        jpeg = row["ответ JPEG"]

        original_correct = original == label
        jpeg_correct = jpeg == label

        changed = original != jpeg

        # Главный результат

        if original_correct:

            self.verdict.configure(
                text="ПРАВИЛЬНО",
                fg="#26734d"
            )

            original_text = (
                f"{self.translate(original)} — правильно"
            )

        else:

            self.verdict.configure(
                text="НЕПРАВИЛЬНО",
                fg="#b44343"
            )

            original_text = (
                f"{self.translate(original)} — неправильно"
            )

        # Ответ нейросети всегда нейтральный

        self.original_value.configure(
            text=original_text,
            fg="#26313d"
        )

        # JPEG

        if jpeg_correct:

            jpeg_text = (
                f"{self.translate(jpeg)} — правильно"
            )

        else:

            jpeg_text = (
                f"{self.translate(jpeg)} — неправильно"
            )

        self.jpeg_value.configure(
            text=jpeg_text,
            fg="#26313d"
        )

        # Изменение классификации

        if changed:

            self.change_label.configure(
                text="Ответ изменился после JPEG-сжатия",
                fg="#a36a16"
            )

        else:

            self.change_label.configure(
                text="Ответ после сжатия не изменился",
                fg="#737d88"
            )

        # Добавление результата в таблицу

        self.add_table_row(
            row,
            original_correct,
            jpeg_correct,
            changed
        )

        # Завершение фотографии

        self.displayed_count += 1

        self.update_scan_progress(0)

        self.image_counter.configure(
            text=(
                f"Проверено фотографий: "
                f"{self.displayed_count}/{detector.TOTAL_IMAGES}"
            )
        )

        self.count_label.configure(
            text=(
                f"{self.displayed_count}/"
                f"{detector.TOTAL_IMAGES}"
            )
        )

        self.status.configure(
            text=(
                f"Распознано фотографий: "
                f"{self.displayed_count}/{detector.TOTAL_IMAGES}"
            )
        )

        self.scanning = False
        self.current_row = None

        self.next_scan_scheduled = True

        # Пауза перед следующей фотографией

        self.root.after(
            550,
            self.continue_scanning
        )

    # ========================================================
    # 12. ПЕРЕХОД К СЛЕДУЮЩЕЙ ФОТОГРАФИИ
    # ========================================================

    def continue_scanning(self):

        self.next_scan_scheduled = False

        self.start_next_scan()

        self.check_completion()

    # ========================================================
    # 13. ДОБАВЛЕНИЕ РЕЗУЛЬТАТА В ТАБЛИЦУ
    # ========================================================

    def add_table_row(
        self,
        row,
        original_correct,
        jpeg_correct,
        changed
    ):

        if changed:

            result = "Ответ изменился"
            tag = "changed"

        elif original_correct and jpeg_correct:

            result = "Правильно"
            tag = "correct"

        else:

            result = "Неправильно"
            tag = "error"

        self.tree.insert(
            "",
            "end",
            values=(
                self.displayed_count + 1,
                self.translate(row["класс"]),
                self.translate(row["ответ"]),
                f"{row['оценка'] * 100:.2f}%",
                self.translate(row["ответ JPEG"]),
                f"{row['оценка JPEG'] * 100:.2f}%",
                result
            ),
            tags=(tag,)
        )

        items = self.tree.get_children()

        if items:
            self.tree.see(items[-1])

    # ========================================================
    # 14. ПРОВЕРКА ЗАВЕРШЕНИЯ
    # ========================================================

    def check_completion(self):

        if not self.worker_finished:
            return

        if self.scanning:
            return

        if self.pending_images:
            return

        if self.next_scan_scheduled:
            return

        if not self.running:
            return

        if self.worker_error:

            self.fail(self.worker_error)
            return

        self.finish()

    # ========================================================
    # 15. ИТОГОВЫЕ РЕЗУЛЬТАТЫ
    # ========================================================

    def finish(self):

        self.running = False

        rows = self.final_rows

        total = len(rows)

        if not total:

            self.fail(
                "Не получено результатов проверки."
            )

            return

        original_correct = sum(
            r["класс"] == r["ответ"]
            for r in rows
        )

        jpeg_correct = sum(
            r["класс"] == r["ответ JPEG"]
            for r in rows
        )

        changes = sum(
            r["ответ"] != r["ответ JPEG"]
            for r in rows
        )

        self.progress["value"] = 100

        self.percent.configure(
            text="100%"
        )

        self.status.configure(
            text="Эксперимент завершён"
        )

        self.start_button.configure(
            state="normal"
        )

        self.random_button.configure(
            state="normal"
        )

        mode_name = (
            "Случайная выборка"
            if self.random_mode
            else "Контрольная выборка"
        )

        self.count_label.configure(
            text=f"{total} изображений"
        )

        self.summary.set(
            f"{mode_name} | "
            f"Оригиналы: {original_correct}/{total} правильно | "
            f"После JPEG: {jpeg_correct}/{total} правильно | "
            f"Изменений: {changes}"
        )

        self.verdict.configure(
            text="ПРОВЕРКА ЗАВЕРШЕНА",
            fg="#26313d"
        )

        self.change_label.configure(
            text="Все фотографии обработаны.",
            fg="#737d88"
        )

    # ========================================================
    # 16. ОБРАБОТКА ОШИБОК
    # ========================================================

    def fail(self, error):

        self.running = False

        self.start_button.configure(
            state="normal"
        )

        self.random_button.configure(
            state="normal"
        )

        self.status.configure(
            text="Ошибка выполнения"
        )

        self.verdict.configure(
            text="ОШИБКА",
            fg="#b44343"
        )

        self.change_label.configure(
            text=str(error),
            fg="#b44343"
        )

        self.add_log(
            "ОШИБКА: " + str(error)
        )

        self.open_logs()

    # ========================================================
    # 17. ЖУРНАЛ ПРОГРАММЫ
    # ========================================================

    def add_log(self, text):

        self.log_lines.append(text)

        if (
            self.log_window is not None
            and self.log_window.winfo_exists()
        ):

            self.log_output.configure(
                state="normal"
            )

            self.log_output.insert(
                "end",
                text + "\n"
            )

            self.log_output.see("end")

            self.log_output.configure(
                state="disabled"
            )

    def open_logs(self):

        if (
            self.log_window is not None
            and self.log_window.winfo_exists()
        ):

            self.log_window.lift()
            return

        self.log_window = tk.Toplevel(
            self.root
        )

        self.log_window.title("Вывод программы")
        self.log_window.geometry("750x500")

        frame = tk.Frame(
            self.log_window
        )

        frame.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=10
        )

        self.log_output = tk.Text(
            frame,
            font=("Consolas", 9),
            wrap="word",
            state="disabled"
        )

        scrollbar = ttk.Scrollbar(
            frame,
            command=self.log_output.yview
        )

        self.log_output.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.log_output.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.log_output.configure(
            state="normal"
        )

        self.log_output.insert(
            "end",
            "\n".join(self.log_lines)
        )

        self.log_output.see("end")

        self.log_output.configure(
            state="disabled"
        )

        self.log_window.protocol(
            "WM_DELETE_WINDOW",
            self.close_logs
        )

    def close_logs(self):

        if self.log_window is not None:
            self.log_window.destroy()

        self.log_window = None
        self.log_output = None


# ============================================================
# 3. ЗАПУСК
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = DetectorApp(root)

    root.mainloop()
