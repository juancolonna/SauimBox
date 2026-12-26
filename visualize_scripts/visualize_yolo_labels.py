#!/usr/bin/env python3
"""
Visualizador simples de patches e labels YOLO.

Uso:
    python visualize_yolo_labels.py

Dependência:
    pip install pillow
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageTk, ImageDraw


class LabelViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("Visualizador de patches e labels YOLO")
        self.root.geometry("900x760")

        self.image_path = None
        self.label_path = None
        self.original_image = None
        self.tk_image = None
        self.image_list = []
        self.image_index = -1

        controls = tk.Frame(root, padx=10, pady=10)
        controls.pack(fill="x")

        tk.Button(
            controls, text="Abrir imagem patch",
            command=self.choose_image, width=22
        ).pack(side="left", padx=5)

        self.previous_button = tk.Button(
            controls, text="← Anterior", command=self.previous_image,
            width=14, state="disabled"
        )
        self.previous_button.pack(side="left", padx=5)

        self.next_button = tk.Button(
            controls, text="Próxima →", command=self.next_image,
            width=14, state="disabled"
        )
        self.next_button.pack(side="left", padx=5)

        self.position_label = tk.Label(controls, text="", padx=10)
        self.position_label.pack(side="left")

        self.info = tk.Label(
            root, text="Escolha uma imagem e seu arquivo .txt correspondente.",
            anchor="w", padx=12
        )
        self.info.pack(fill="x")

        self.canvas = tk.Canvas(root, background="#222222")
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)

        self.image_name = tk.Label(root, text="Imagem: —", anchor="w", padx=12)
        self.image_name.pack(fill="x")
        self.label_name = tk.Label(root, text="Label: —", anchor="w", padx=12)
        self.label_name.pack(fill="x", pady=(0, 10))

        self.root.bind("<Configure>", self.on_resize)
        self.root.bind("<Left>", lambda event: self.previous_image())
        self.root.bind("<Right>", lambda event: self.next_image())

    def choose_image(self):
        filename = filedialog.askopenfilename(
            title="Selecione o patch",
            filetypes=[("Imagens", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Todos", "*.*")]
        )
        if not filename:
            return

        try:
            image_path = Path(filename)
            image = Image.open(image_path).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Erro ao abrir imagem", str(exc))
            return

        # Estrutura YOLO: images/<split>/arquivo.png -> labels/<split>/arquivo.txt
        parts = list(image_path.parts)
        if "images" not in parts:
            messagebox.showwarning(
                "Estrutura não reconhecida",
                "Não encontrei a pasta 'images' no caminho selecionado.\n\n"
                "Selecione uma imagem dentro de images/train, images/val ou images/test."
            )
            return

        images_index = len(parts) - 1 - parts[::-1].index("images")
        label_parts = parts.copy()
        label_parts[images_index] = "labels"
        label_path = Path(*label_parts).with_suffix(".txt")

        # Navegação limitada à pasta do split selecionado (train, val ou test).
        supported = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        self.image_list = sorted(
            (item for item in image_path.parent.iterdir()
             if item.is_file() and item.suffix.lower() in supported),
            key=lambda item: item.name.lower()
        )
        self.image_index = self.image_list.index(image_path)
        self.load_current_image()

    def load_current_image(self):
        if not self.image_list or self.image_index < 0:
            return

        self.image_path = self.image_list[self.image_index]
        try:
            self.original_image = Image.open(self.image_path).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Erro ao abrir imagem", str(exc))
            return

        parts = list(self.image_path.parts)
        images_index = len(parts) - 1 - parts[::-1].index("images")
        label_parts = parts.copy()
        label_parts[images_index] = "labels"
        self.label_path = Path(*label_parts).with_suffix(".txt")

        self.image_name.config(text=f"Imagem: {self.image_path}")
        self.label_name.config(text=f"Label: {self.label_path}")
        self.position_label.config(
            text=f"{self.image_index + 1} / {len(self.image_list)}"
        )
        self.previous_button.config(
            state="normal" if self.image_index > 0 else "disabled"
        )
        self.next_button.config(
            state="normal" if self.image_index < len(self.image_list) - 1 else "disabled"
        )

        if not self.label_path.is_file():
            self.canvas.delete("all")
            self.display_image(self.original_image)
            self.info.config(
                text=f"{self.original_image.width} x {self.original_image.height} pixels | Label não encontrado"
            )
            messagebox.showwarning(
                "Label não encontrado",
                f"Não foi encontrado o arquivo correspondente:\n\n{self.label_path}\n\n"
                "A imagem será exibida sem bounding boxes."
            )
            return

        self.render()

    def previous_image(self):
        if self.image_index > 0:
            self.image_index -= 1
            self.load_current_image()

    def next_image(self):
        if self.image_index < len(self.image_list) - 1:
            self.image_index += 1
            self.load_current_image()

    def read_boxes(self, width, height):
        boxes = []
        if self.label_path is None or not self.label_path.is_file():
            return boxes, "Arquivo de label não encontrado."

        text = self.label_path.read_text(encoding="utf-8").strip()
        if not text:
            return boxes, "Arquivo de label vazio (patch negativo)."

        for line_number, line in enumerate(text.splitlines(), start=1):
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(
                    f"Linha {line_number}: esperado class x_center y_center width height."
                )

            class_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:])

            if not all(0 <= value <= 1 for value in (xc, yc, bw, bh)):
                raise ValueError(f"Linha {line_number}: coordenada fora de [0, 1].")
            if bw <= 0 or bh <= 0:
                raise ValueError(f"Linha {line_number}: largura/altura deve ser positiva.")

            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height
            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height
            boxes.append((class_id, x1, y1, x2, y2))

        return boxes, f"{len(boxes)} bounding box(es) carregada(s)."

    def render(self):
        if self.original_image is None:
            return

        image = self.original_image.copy()
        draw = ImageDraw.Draw(image)

        try:
            boxes, status = self.read_boxes(*image.size)
            for class_id, x1, y1, x2, y2 in boxes:
                draw.rectangle((x1, y1, x2, y2), outline="#00ff55", width=2)
                draw.text((x1 + 3, max(0, y1 - 14)), str(class_id), fill="#00ff55")
        except Exception as exc:
            messagebox.showerror("Erro no arquivo de label", str(exc))
            status = "Erro ao interpretar o label."

        self.info.config(
            text=f"{image.width} x {image.height} pixels | {status}"
        )
        self.display_image(image)

    def display_image(self, image):
        self.root.update_idletasks()
        max_w = max(200, self.canvas.winfo_width() - 20)
        max_h = max(200, self.canvas.winfo_height() - 20)

        scale = min(max_w / image.width, max_h / image.height)
        new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        resized = image.resize(new_size, Image.Resampling.NEAREST)

        self.tk_image = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        x = (self.canvas.winfo_width() - new_size[0]) // 2
        y = (self.canvas.winfo_height() - new_size[1]) // 2
        self.canvas.create_image(x, y, anchor="nw", image=self.tk_image)

    def on_resize(self, event):
        if event.widget == self.root and self.original_image is not None:
            self.render()


if __name__ == "__main__":
    root = tk.Tk()
    app = LabelViewer(root)
    root.mainloop()
