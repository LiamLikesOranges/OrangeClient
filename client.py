import importlib
import inspect
import os
import sys
import threading
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
import tkinter as tk


APP_NAME = "OrangeGlasses Studio"
DEFAULT_PROJECT = Path(
    os.environ.get(
        "ORANGEGLASSES_PROJECT_ROOT",
        r"F:\LIAM\Documents\OrangeGlassesStudio",
    )
)
CHECKPOINT_EXTENSIONS = {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}

THEMES = {
    "Orange": {
        "bg": "#101216", "panel": "#181c23", "hover": "#292f39",
        "input": "#0c0f13", "accent": "#ff7900",
        "accent_hover": "#ff9638", "secondary": "#00d9ef",
        "fg": "#f0f2f5", "muted": "#a0a8b5",
        "green": "#62df9a", "red": "#ff626f", "border": "#303844",
    },
    "Midnight": {
        "bg": "#0a0b12", "panel": "#131522", "hover": "#24283c",
        "input": "#080911", "accent": "#a78bfa",
        "accent_hover": "#c4b5fd", "secondary": "#67e8f9",
        "fg": "#f3f1ff", "muted": "#a4a6bd",
        "green": "#6ee7b7", "red": "#fb7185", "border": "#303149",
    },
    "Ocean": {
        "bg": "#08141c", "panel": "#10232e", "hover": "#1c3848",
        "input": "#071018", "accent": "#18b6d9",
        "accent_hover": "#50d6f0", "secondary": "#83e8cb",
        "fg": "#e9f8ff", "muted": "#98b5c2",
        "green": "#6ee7b7", "red": "#ff7b88", "border": "#254250",
    },
    "Light": {
        "bg": "#edf0f5", "panel": "#ffffff", "hover": "#e2e7ef",
        "input": "#f6f8fb", "accent": "#e96b00",
        "accent_hover": "#ff8a24", "secondary": "#087e99",
        "fg": "#18202b", "muted": "#647184",
        "green": "#16794b", "red": "#c52e42", "border": "#d1d8e2",
    },
}

EXTENSION_ORDER = {
    ".pt": 0,
    ".pth": 1,
    ".ckpt": 2,
    ".bin": 3,
    ".safetensors": 4,
}

FONT = ("Segoe UI", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_BOLD = ("Segoe UI", 10, "bold")


def human_size(size):
    size = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def checkpoint_sort_key(path):
    name = path.name.lower()
    return (
        EXTENSION_ORDER.get(path.suffix.lower(), 99),
        0 if "best" in name else 1,
        0 if "instruct" in name else 1,
        name,
    )


def extract_text(result):
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        for key in ("text", "response", "output", "generated_text", "content"):
            if key in result:
                return str(result[key])
        return str(result)
    if isinstance(result, (tuple, list)):
        for item in reversed(result):
            if isinstance(item, str):
                return item
    return str(result)


def invoke_compatible(function, values):
    signature = inspect.signature(function)
    params = signature.parameters
    has_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params.values()
    )

    aliases = {
        "model": ("model", "loaded_model", "network"),
        "tokenizer": ("tokenizer",),
        "tokenizer_path": ("tokenizer_path", "tokenizer_file", "tokenizer_json"),
        "prompt": ("prompt", "text", "input_text", "user_prompt"),
        "max_tokens": ("max_tokens", "max_new_tokens", "max_length", "tokens"),
        "max_new_tokens": ("max_new_tokens", "max_tokens", "max_length", "tokens"),
        "temperature": ("temperature", "temp"),
        "top_p": ("top_p", "topp"),
        "top_k": ("top_k", "topk"),
        "device": ("device", "map_location"),
        "context_size": ("context_size", "max_context", "block_size"),
    }

    kwargs = {}
    for key, value in values.items():
        match = next(
            (
                candidate
                for candidate in aliases.get(key, (key,))
                if candidate in params
                and params[candidate].kind != inspect.Parameter.POSITIONAL_ONLY
            ),
            None,
        )
        if match:
            kwargs[match] = value
        elif has_kwargs:
            kwargs[key] = value

    positional = []
    for name, parameter in params.items():
        if parameter.kind != inspect.Parameter.POSITIONAL_ONLY:
            continue
        if name in kwargs:
            positional.append(kwargs.pop(name))
        elif parameter.default is inspect.Parameter.empty:
            raise TypeError(
                f"{function.__name__} requires positional-only argument {name!r}"
            )
        else:
            break

    return function(*positional, **kwargs)


class OrangeGlasses:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title(APP_NAME)
        self.root.geometry("1180x780")
        self.root.minsize(850, 600)

        self.theme_name = "Orange"
        self.c = dict(THEMES[self.theme_name])

        self.project_root = self._find_project_root()
        self.model_dir = self.project_root / "models"
        self.tokenizer_path = self.project_root / "data" / "v15" / "tokenizer.json"

        self.sample = None
        self.sample_error = None
        self.backend_lock = threading.Lock()
        self.generation_lock = threading.Lock()

        self.loaded_model = None
        self.loaded_config = None
        self.loaded_metadata = None
        self.loaded_tokenizer = None
        self.loaded_checkpoint = None
        self.loaded_device = None

        self.loading_model = False
        self.chat_busy = False
        self.load_generation = 0
        self.generation_id = 0

        self.chats = {}
        self.current_chat_id = None

        self.max_tokens = tk.IntVar(value=128)
        self.temperature = tk.DoubleVar(value=0.7)
        self.top_p = tk.DoubleVar(value=0.9)
        self.top_k = tk.IntVar(value=40)
        self.status_var = tk.StringVar(value="Choose a checkpoint to get started.")
        self.model_var = tk.StringVar(value="No model loaded")

        self._configure_style()
        self._build_ui()
        self.new_chat()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _find_project_root(self):
        env = os.environ.get("ORANGEGLASSES_PROJECT_ROOT")
        candidates = [
            Path(env).expanduser() if env else None,
            DEFAULT_PROJECT,
            Path(sys.executable).resolve().parent,
            Path(__file__).resolve().parent,
        ]

        for candidate in candidates:
            if candidate and (candidate / "sample.py").is_file():
                return candidate.resolve()

        return DEFAULT_PROJECT

    @property
    def c_bg(self):
        return self.c["bg"]

    def _configure_style(self):
        self.root.configure(bg=self.c["bg"])
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Treeview",
            background=self.c["panel"],
            foreground=self.c["fg"],
            fieldbackground=self.c["panel"],
            rowheight=27,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background=self.c["hover"],
            foreground=self.c["secondary"],
            font=FONT_BOLD,
            relief="flat",
        )
        style.configure(
            "TCombobox",
            fieldbackground=self.c["input"],
            background=self.c["panel"],
            foreground=self.c["fg"],
            arrowcolor=self.c["accent"],
        )
        style.configure(
            "TProgressbar",
            troughcolor=self.c["panel"],
            background=self.c["accent"],
        )

    def label(self, parent, text="", color=None, font=FONT, **kwargs):
        return tk.Label(
            parent,
            text=text,
            bg=kwargs.pop("bg", parent.cget("bg")),
            fg=color or self.c["fg"],
            font=font,
            anchor=kwargs.pop("anchor", "w"),
            **kwargs,
        )

    def panel(self, parent, **kwargs):
        return tk.Frame(
            parent,
            bg=self.c["panel"],
            highlightbackground=self.c["border"],
            highlightthickness=1,
            **kwargs,
        )

    def button(self, parent, text, command, accent=False, **kwargs):
        bg = self.c["accent"] if accent else self.c["panel"]
        hover = self.c["accent_hover"] if accent else self.c["hover"]
        fg = self.c["bg"] if accent else self.c["fg"]

        button = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover,
            activeforeground=fg,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=FONT_BOLD,
            padx=12,
            pady=8,
            **kwargs,
        )
        button.bind(
            "<Enter>",
            lambda event: event.widget.configure(
                bg=hover if str(event.widget["state"]) != "disabled" else bg
            ),
        )
        button.bind(
            "<Leave>",
            lambda event: event.widget.configure(bg=bg),
        )
        return button

    def _build_ui(self):
        shell = tk.Frame(self.root, bg=self.c["bg"])
        shell.pack(fill="both", expand=True)

        self.sidebar = tk.Frame(shell, bg=self.c["panel"], width=245)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        self.label(
            self.sidebar,
            "◉  ORANGEGLASSES",
            self.c["accent"],
            ("Segoe UI", 12, "bold"),
            bg=self.c["panel"],
        ).pack(anchor="w", padx=17, pady=(22, 18))

        self.button(
            self.sidebar, "+ New chat", self.new_chat, accent=True
        ).pack(fill="x", padx=12, pady=(0, 15))

        self.label(
            self.sidebar, "CHATS", self.c["muted"], FONT_SMALL,
            bg=self.c["panel"],
        ).pack(anchor="w", padx=15, pady=(0, 6))

        self.chat_list = tk.Listbox(
            self.sidebar,
            bg=self.c["panel"],
            fg=self.c["fg"],
            selectbackground=self.c["hover"],
            selectforeground=self.c["fg"],
            activestyle="none",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            exportselection=False,
        )
        self.chat_list.pack(fill="both", expand=True, padx=10)
        self.chat_list.bind("<<ListboxSelect>>", self._on_chat_select)
        self.chat_list.bind("<Double-Button-1>", lambda _: self.rename_chat())

        bottom = tk.Frame(self.sidebar, bg=self.c["panel"])
        bottom.pack(fill="x", padx=10, pady=12)

        self.button(bottom, "Rename chat", self.rename_chat).pack(fill="x", pady=3)
        self.button(bottom, "Delete chat", self.delete_chat).pack(fill="x", pady=3)
        self.button(bottom, "Select model", self.open_model_manager).pack(fill="x", pady=3)
        self.button(bottom, "Settings", self.open_settings).pack(fill="x", pady=3)
        self.button(bottom, "Project folder", self.choose_project_root).pack(fill="x", pady=3)

        main = tk.Frame(shell, bg=self.c["bg"])
        main.pack(side="left", fill="both", expand=True)

        top = tk.Frame(main, bg=self.c["bg"])
        top.pack(fill="x", padx=22, pady=(20, 12))

        self.chat_title = self.label(
            top, "New chat", self.c["fg"], ("Segoe UI", 17, "bold"),
            bg=self.c["bg"],
        )
        self.chat_title.pack(anchor="w")

        self.model_label = self.label(
            top, "No model loaded", self.c["muted"], FONT_SMALL,
            bg=self.c["bg"],
        )
        self.model_label.pack(anchor="w", pady=(4, 0))

        self.button(top, "Clear", self.clear_chat).pack(side="right")

        self.messages_canvas = tk.Canvas(
            main, bg=self.c["bg"], highlightthickness=0, bd=0
        )
        scrollbar = ttk.Scrollbar(
            main, orient="vertical", command=self.messages_canvas.yview
        )
        self.messages_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y", padx=(0, 10))
        self.messages_canvas.pack(
            side="left", fill="both", expand=True, padx=(22, 0), pady=(0, 10)
        )

        self.messages_frame = tk.Frame(self.messages_canvas, bg=self.c["bg"])
        self.canvas_window = self.messages_canvas.create_window(
            (0, 0), window=self.messages_frame, anchor="nw"
        )
        self.messages_frame.bind(
            "<Configure>",
            lambda _: self.messages_canvas.configure(
                scrollregion=self.messages_canvas.bbox("all")
            ),
        )
        self.messages_canvas.bind(
            "<Configure>",
            lambda event: self.messages_canvas.itemconfigure(
                self.canvas_window, width=event.width
            ),
        )

        self.composer = self.panel(main)
        self.composer.pack(fill="x", padx=22, pady=(0, 8))

        self.chat_input = tk.Text(
            self.composer,
            height=3,
            bg=self.c["input"],
            fg=self.c["fg"],
            insertbackground=self.c["fg"],
            selectbackground=self.c["hover"],
            relief="flat",
            wrap="word",
            font=("Segoe UI", 11),
            padx=12,
            pady=10,
            undo=True,
        )
        self.chat_input.pack(
            side="left", fill="both", expand=True, padx=(10, 4), pady=10
        )
        self.chat_input.bind("<Control-Return>", self._send_event)

        self.send_button = self.button(
            self.composer, "Send  ➤", self.send_message, accent=True
        )
        self.send_button.pack(side="right", padx=10, pady=10)

        self.label(
            main, textvariable=self.status_var, color=self.c["muted"],
            font=FONT_SMALL, bg=self.c["bg"],
        ).pack(anchor="w", padx=23, pady=(0, 12))

    # ---------------------------------------------------------
    # Project and backend
    # ---------------------------------------------------------

    def choose_project_root(self):
        folder = filedialog.askdirectory(
            title="Choose OrangeGlassesStudio project folder",
            initialdir=str(self.project_root if self.project_root.is_dir() else Path.home()),
            parent=self.root,
        )
        if not folder:
            return

        root = Path(folder).resolve()
        if not (root / "sample.py").is_file():
            messagebox.showerror(
                "sample.py not found",
                "Choose a folder containing sample.py.",
                parent=self.root,
            )
            return

        if self.loaded_model is not None:
            if not messagebox.askyesno(
                "Change project",
                "Changing the project folder unloads the current model. Continue?",
                parent=self.root,
            ):
                return

        self.unload_model()
        self.project_root = root
        self.model_dir = root / "models"
        self.tokenizer_path = root / "data" / "v15" / "tokenizer.json"
        self.sample = None
        self.sample_error = None
        self.status_var.set(f"Project folder: {root}")

    def _import_backend(self):
        with self.backend_lock:
            if self.sample is not None:
                return self.sample

            if self.sample_error is not None:
                raise RuntimeError(self.sample_error)

            sample_path = self.project_root / "sample.py"
            if not sample_path.is_file():
                raise FileNotFoundError(
                    f"sample.py was not found in:\n{self.project_root}\n\n"
                    "Use Project folder to choose your project directory."
                )

            root_text = str(self.project_root)
            if root_text not in sys.path:
                sys.path.insert(0, root_text)

            # Avoid reusing a sample module loaded from a different project.
            if "sample" in sys.modules:
                existing = getattr(sys.modules["sample"], "__file__", None)
                if existing and Path(existing).resolve() != sample_path.resolve():
                    del sys.modules["sample"]

            try:
                self.sample = importlib.import_module("sample")
            except Exception:
                self.sample_error = traceback.format_exc()
                raise RuntimeError(
                    "Could not import sample.py:\n\n" + self.sample_error
                )

            if not callable(getattr(self.sample, "load_model", None)):
                raise RuntimeError("sample.py must provide load_model().")
            if not callable(getattr(self.sample, "generate", None)):
                raise RuntimeError("sample.py must provide generate().")

            return self.sample

    def unload_model(self):
        self.loaded_model = None
        self.loaded_config = None
        self.loaded_metadata = None
        self.loaded_tokenizer = None
        self.loaded_checkpoint = None
        self.loaded_device = None
        self.model_var.set("No model loaded")
        self.model_label.configure(text="No model loaded")
        self.status_var.set("Model unloaded.")

    # ---------------------------------------------------------
    # Chats
    # ---------------------------------------------------------

    def new_chat(self):
        chat_id = uuid.uuid4().hex[:12]
        self.chats[chat_id] = {
            "title": "New chat",
            "messages": [],
            "created": datetime.now(),
        }
        self.current_chat_id = chat_id
        self.refresh_chat_list()
        self.render_messages()
        if hasattr(self, "chat_input"):
            self.chat_input.focus_set()

    def current_chat(self):
        return self.chats.get(self.current_chat_id)

    def _on_chat_select(self, _event=None):
        selection = self.chat_list.curselection()
        ids = list(self.chats)
        if selection and selection[0] < len(ids):
            self.current_chat_id = ids[selection[0]]
            self.refresh_chat_list()
            self.render_messages()

    def refresh_chat_list(self):
        if not hasattr(self, "chat_list"):
            return
        self.chat_list.delete(0, "end")
        ids = list(self.chats)
        for chat_id in ids:
            prefix = "●  " if chat_id == self.current_chat_id else "   "
            self.chat_list.insert("end", prefix + self.chats[chat_id]["title"])
        if self.current_chat_id in ids:
            index = ids.index(self.current_chat_id)
            self.chat_list.selection_set(index)
            self.chat_list.activate(index)

    def rename_chat(self):
        chat = self.current_chat()
        if not chat:
            return
        title = simpledialog.askstring(
            "Rename chat", "Chat name:", initialvalue=chat["title"], parent=self.root
        )
        if title and title.strip():
            chat["title"] = title.strip()[:80]
            self.refresh_chat_list()
            self.chat_title.configure(text=chat["title"])

    def delete_chat(self):
        chat = self.current_chat()
        if not chat:
            return
        if not messagebox.askyesno(
            "Delete chat", f"Delete “{chat['title']}”?", parent=self.root
        ):
            return
        del self.chats[self.current_chat_id]
        self.new_chat()

    def clear_chat(self):
        chat = self.current_chat()
        if chat and chat["messages"] and messagebox.askyesno(
            "Clear messages", "Clear all messages in this chat?", parent=self.root
        ):
            chat["messages"].clear()
            self.render_messages()

    def add_message(self, role, text):
        chat = self.current_chat()
        if not chat:
            return
        chat["messages"].append({
            "role": role,
            "text": text,
            "time": datetime.now().strftime("%H:%M"),
        })
        if role == "user" and chat["title"] == "New chat":
            title = " ".join(text.split())
            chat["title"] = title[:36] + ("…" if len(title) > 36 else "")
            self.refresh_chat_list()
        self.render_messages()

    def render_messages(self):
        if not hasattr(self, "messages_frame"):
            return

        for child in self.messages_frame.winfo_children():
            child.destroy()

        chat = self.current_chat()
        if not chat:
            return

        self.chat_title.configure(text=chat["title"])

        if not chat["messages"]:
            self.label(
                self.messages_frame, "◉", self.c["accent"],
                ("Segoe UI Symbol", 42), bg=self.c["bg"],
            ).pack(pady=(95, 0))
            self.label(
                self.messages_frame, "OrangeGlasses", self.c["fg"],
                ("Segoe UI", 23, "bold"), bg=self.c["bg"],
            ).pack()
            self.label(
                self.messages_frame, "Start a conversation",
                self.c["muted"], FONT, bg=self.c["bg"],
            ).pack(pady=4)
        else:
            for message in chat["messages"]:
                self._render_message(message)

        self.root.after_idle(self._scroll_bottom)

    def _scroll_bottom(self):
        try:
            self.messages_canvas.yview_moveto(1.0)
        except tk.TclError:
            pass

    def _render_message(self, message):
        role = message["role"]
        is_user = role == "user"
        bubble_bg = self.c["hover"] if is_user else self.c["panel"]

        row = tk.Frame(self.messages_frame, bg=self.c["bg"])
        row.pack(fill="x", pady=5, padx=(40, 0) if is_user else (0, 40))

        bubble = tk.Frame(
            row, bg=bubble_bg,
            highlightbackground=self.c["border"], highlightthickness=1,
        )
        bubble.pack(side="right" if is_user else "left")

        header = tk.Frame(bubble, bg=bubble_bg)
        header.pack(fill="x", padx=12, pady=(8, 3))

        title = "You" if is_user else (
            "Error" if role == "error" else "OrangeGlasses"
        )
        color = self.c["secondary"] if is_user else (
            self.c["red"] if role == "error" else self.c["accent"]
        )
        self.label(header, title, color, FONT_BOLD, bg=bubble_bg).pack(side="left")
        self.label(
            header, message.get("time", ""), self.c["muted"],
            FONT_SMALL, bg=bubble_bg,
        ).pack(side="right", padx=(12, 0))

        width = max(280, min(self.root.winfo_width() - 410, 720))
        tk.Label(
            bubble,
            text=message["text"],
            bg=bubble_bg,
            fg=self.c["fg"],
            font=("Segoe UI", 11),
            justify="left",
            anchor="w",
            wraplength=width,
        ).pack(fill="x", padx=12, pady=(2, 10))

    # ---------------------------------------------------------
    # Checkpoint browser
    # ---------------------------------------------------------

    def open_model_manager(self):
        win = tk.Toplevel(self.root)
        win.title("Select checkpoint")
        win.geometry("1050x650")
        win.minsize(760, 450)
        win.configure(bg=self.c["bg"])

        outer = tk.Frame(win, bg=self.c["bg"])
        outer.pack(fill="both", expand=True, padx=16, pady=16)

        self.label(
            outer, "Select a model", self.c["fg"],
            ("Segoe UI", 20, "bold"), bg=self.c["bg"],
        ).pack(anchor="w")

        folder_var = tk.StringVar(value=str(self.model_dir))
        folder_row = tk.Frame(outer, bg=self.c["bg"])
        folder_row.pack(fill="x", pady=12)

        tk.Entry(
            folder_row, textvariable=folder_var,
            bg=self.c["input"], fg=self.c["fg"],
            insertbackground=self.c["fg"], relief="flat",
        ).pack(side="left", fill="x", expand=True, ipady=7)

        count_var = tk.StringVar(value="Choose a folder and scan.")
        self.label(
            outer, textvariable=count_var, color=self.c["secondary"],
            font=FONT_SMALL, bg=self.c["bg"],
        ).pack(anchor="w", pady=(0, 6))

        table_frame = tk.Frame(outer, bg=self.c["bg"])
        table_frame.pack(fill="both", expand=True)

        columns = ("name", "type", "size", "modified", "path")
        tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        for key, heading, width in (
            ("name", "Checkpoint", 240),
            ("type", "Type", 85),
            ("size", "Size", 95),
            ("modified", "Modified", 145),
            ("path", "Full path", 420),
        ):
            tree.heading(key, text=heading)
            tree.column(key, width=width, minwidth=70)
        tree.column("size", anchor="e")
        tree.column("type", anchor="center")

        ys = ttk.Scrollbar(table_frame, orient="vertical", command=tree.yview)
        xs = ttk.Scrollbar(table_frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        tree.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        search_var = tk.StringVar()
        search_row = tk.Frame(outer, bg=self.c["bg"])
        search_row.pack(fill="x", pady=8)
        self.label(
            search_row, "Filter", self.c["muted"], FONT_SMALL, bg=self.c["bg"]
        ).pack(side="left", padx=(0, 8))
        tk.Entry(
            search_row, textvariable=search_var, width=35,
            bg=self.c["input"], fg=self.c["fg"],
            insertbackground=self.c["fg"], relief="flat",
        ).pack(side="left", ipady=5)

        files = []
        visible_paths = {}

        def refresh():
            for item in tree.get_children():
                tree.delete(item)
            visible_paths.clear()

            query = search_var.get().strip().lower()
            candidates = [
                path for path in files
                if not query or query in path.name.lower() or query in str(path).lower()
            ]
            candidates.sort(key=checkpoint_sort_key)

            for path in candidates:
                try:
                    stat = path.stat()
                    size = human_size(stat.st_size)
                    modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                except OSError:
                    size, modified = "Unavailable", "Unavailable"

                item_id = tree.insert(
                    "", "end",
                    values=(path.name, path.suffix.lower(), size, modified, str(path)),
                )
                visible_paths[item_id] = path

            count_var.set(f"{len(candidates)} shown · {len(files)} found")

        def scan():
            folder = Path(folder_var.get().strip()).expanduser()
            if not folder.is_dir():
                messagebox.showwarning(
                    "Folder not found", "Choose an existing folder.", parent=win
                )
                return

            self.model_dir = folder
            count_var.set("Scanning checkpoints…")
            win.update_idletasks()
            files.clear()

            def walk():
                found = []
                try:
                    for current, dirs, filenames in os.walk(folder):
                        dirs[:] = [
                            name for name in dirs
                            if name not in {".git", "__pycache__", "node_modules"}
                        ]
                        for filename in filenames:
                            path = Path(current) / filename
                            if path.suffix.lower() in CHECKPOINT_EXTENSIONS:
                                found.append(path)
                except OSError:
                    pass
                found.sort(key=checkpoint_sort_key)
                self.root.after(0, lambda: scan_done(found))

            threading.Thread(target=walk, daemon=True).start()

        def scan_done(found):
            if not win.winfo_exists():
                return
            files[:] = found
            refresh()

        def browse():
            folder = filedialog.askdirectory(
                title="Choose checkpoint folder",
                initialdir=str(self.model_dir if self.model_dir.is_dir() else Path.home()),
                parent=win,
            )
            if folder:
                folder_var.set(folder)
                scan()

        def load_selected(_event=None):
            selection = tree.selection()
            if not selection:
                messagebox.showinfo(
                    "Select checkpoint", "Choose a checkpoint first.", parent=win
                )
                return
            path = visible_paths.get(selection[0])
            if path:
                win.destroy()
                self.load_checkpoint(path)

        buttons = tk.Frame(outer, bg=self.c["bg"])
        buttons.pack(fill="x", pady=(10, 0))
        self.button(buttons, "Browse…", browse).pack(side="left")
        self.button(buttons, "Scan", scan, accent=True).pack(side="left", padx=6)
        self.button(buttons, "Load selected", load_selected, accent=True).pack(side="left")
        self.button(buttons, "Close", win.destroy).pack(side="right")

        tree.bind("<Double-1>", load_selected)
        search_var.trace_add("write", lambda *_: refresh())
        scan()

    # ---------------------------------------------------------
    # Model loading: lazy import and background construction
    # ---------------------------------------------------------

    def choose_tokenizer(self):
        path = filedialog.askopenfilename(
            title="Choose tokenizer JSON",
            initialdir=str(
                self.tokenizer_path.parent
                if self.tokenizer_path.parent.is_dir()
                else self.project_root
            ),
            filetypes=[("Tokenizer JSON", "*.json"), ("All files", "*.*")],
            parent=self.root,
        )
        if path:
            self.tokenizer_path = Path(path).resolve()
            self.status_var.set(f"Tokenizer selected: {self.tokenizer_path.name}")

    def load_checkpoint(self, checkpoint_path):
        if self.loading_model:
            self.status_var.set("A model is already loading.")
            return

        checkpoint_path = Path(checkpoint_path).resolve()
        if not checkpoint_path.is_file():
            messagebox.showerror(
                "Checkpoint not found", str(checkpoint_path), parent=self.root
            )
            return

        if not self.tokenizer_path.is_file():
            messagebox.showwarning(
                "Tokenizer not found",
                "Choose the tokenizer JSON file for this model.",
                parent=self.root,
            )
            self.choose_tokenizer()
            if not self.tokenizer_path.is_file():
                return

        self.loading_model = True
        self.load_generation += 1
        generation = self.load_generation
        tokenizer_path = self.tokenizer_path.resolve()

        self.send_button.configure(state="disabled")
        self.model_label.configure(text="Initializing backend…")
        self.model_var.set(checkpoint_path.name)
        self.status_var.set("Importing backend and loading checkpoint…")

        threading.Thread(
            target=self._load_worker,
            args=(generation, checkpoint_path, tokenizer_path),
            daemon=True,
        ).start()

    def _load_worker(self, generation, checkpoint_path, tokenizer_path):
        try:
            backend = self._import_backend()
            self._safe_status("Backend ready. Resolving device…")

            if callable(getattr(backend, "resolve_device", None)):
                device = backend.resolve_device("auto")
            else:
                import torch
                device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                )

            self._safe_status(f"Loading checkpoint on {device}…")

            # Keep this call as the single model-construction entry point.
            # sample.py owns architecture construction and checkpoint restoration.
            model, config, metadata = backend.load_model(
                model_path=checkpoint_path,
                tokenizer_path=tokenizer_path,
                device=device,
            )

            self._safe_status("Loading tokenizer…")
            tokenizer = self._load_tokenizer(backend, tokenizer_path)

            self.root.after(
                0,
                lambda: self._load_success(
                    generation, checkpoint_path, model,
                    config, metadata, device, tokenizer,
                ),
            )

        except Exception:
            error = traceback.format_exc()
            print("\n[MODEL LOAD ERROR]\n" + error, flush=True)
            self.root.after(
                0, lambda error=error: self._load_failure(generation, error)
            )

    @staticmethod
    def _load_tokenizer(backend, tokenizer_path):
        for name in ("load_tokenizer", "Tokenizer", "ByteBPETokenizer"):
            loader = getattr(backend, name, None)
            if not callable(loader):
                continue
            try:
                return loader(tokenizer_path)
            except (TypeError, AttributeError):
                return loader(str(tokenizer_path))

        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(tokenizer_path))

    def _safe_status(self, text):
        try:
            self.root.after(0, lambda: self.status_var.set(text))
        except tk.TclError:
            pass

    def _load_success(
        self, generation, path, model, config, metadata, device, tokenizer
    ):
        if generation != self.load_generation:
            return

        self.loaded_checkpoint = path
        self.loaded_model = model
        self.loaded_config = config
        self.loaded_metadata = metadata
        self.loaded_device = device
        self.loaded_tokenizer = tokenizer
        self.loading_model = False

        self.model_var.set(path.name)
        self.model_label.configure(text=f"{path.name} · {device}")
        self.status_var.set("Model loaded. Ready to chat.")
        self.send_button.configure(state="normal")

    def _load_failure(self, generation, error):
        if generation != self.load_generation:
            return

        self.loading_model = False
        self.loaded_model = None
        self.loaded_config = None
        self.loaded_metadata = None
        self.loaded_tokenizer = None
        self.loaded_checkpoint = None
        self.loaded_device = None

        self.model_var.set("Model failed to load")
        self.model_label.configure(text="Load failed — see terminal.")
        self.status_var.set("Model loading failed.")
        self.send_button.configure(state="normal")

        messagebox.showerror(
            "Model loading failed", error[-7000:], parent=self.root
        )

    # ---------------------------------------------------------
    # Generation: reuse the loaded model
    # ---------------------------------------------------------

    def _send_event(self, _event=None):
        self.send_message()
        return "break"

    def send_message(self):
        if self.chat_busy or self.loading_model:
            return

        if self.loaded_model is None:
            if messagebox.askyesno(
                "No model loaded", "Choose a checkpoint now?", parent=self.root
            ):
                self.open_model_manager()
            return

        prompt = self.chat_input.get("1.0", "end").strip()
        if not prompt:
            return

        chat_id = self.current_chat_id
        chat = self.current_chat()
        if not chat:
            return

        history = []
        pending_user = None
        for message in chat["messages"]:
            if message["role"] == "user":
                pending_user = message["text"]
            elif message["role"] == "assistant" and pending_user is not None:
                history.append((pending_user, message["text"]))
                pending_user = None

        self.chat_input.delete("1.0", "end")
        self.add_message("user", prompt)

        self.chat_busy = True
        self.generation_id += 1
        request_id = self.generation_id

        self.send_button.configure(state="disabled", text="Generating…")
        self.status_var.set("Generating response…")

        # Keep stable references; generation does not reconstruct the model.
        args = {
            "chat_id": chat_id,
            "request_id": request_id,
            "prompt": prompt,
            "history": history,
            "model": self.loaded_model,
            "tokenizer": self.loaded_tokenizer,
            "config": self.loaded_config,
            "metadata": self.loaded_metadata,
            "device": self.loaded_device,
            "settings": {
                "max_tokens": self.max_tokens.get(),
                "temperature": self.temperature.get(),
                "top_p": self.top_p.get(),
                "top_k": self.top_k.get(),
            },
        }

        threading.Thread(
            target=self._generation_worker, kwargs=args, daemon=True
        ).start()

    def _generation_worker(
        self, chat_id, request_id, prompt, history, model,
        tokenizer, config, metadata, device, settings,
    ):
        try:
            backend = self._import_backend()

            if callable(getattr(backend, "make_prompt", None)):
                formatted_prompt = backend.make_prompt(
                    user_message=prompt,
                    history=history,
                )
            else:
                formatted_prompt = prompt

            context_size = self._get_context_size(config, metadata)

            values = {
                "model": model,
                "tokenizer": tokenizer,
                "prompt": formatted_prompt,
                "device": device,
                "context_size": context_size,
                "max_tokens": settings["max_tokens"],
                "max_new_tokens": settings["max_tokens"],
                "temperature": settings["temperature"],
                "top_p": settings["top_p"],
                "top_k": settings["top_k"],
            }

            signature = inspect.signature(backend.generate)
            params = signature.parameters

            if "end_token_id" in params or "stop_token_ids" in params:
                token_id = self._get_special_token_id(tokenizer, "<|end|>")
                if token_id is not None:
                    if "end_token_id" in params:
                        values["end_token_id"] = token_id
                    if "stop_token_ids" in params:
                        values["stop_token_ids"] = {token_id}

            if "repetition_penalty" in params:
                values["repetition_penalty"] = 1.0

            # Serializing generation prevents concurrent calls into one model.
            with self.generation_lock:
                result = invoke_compatible(backend.generate, values)

            answer = extract_text(result).strip()
            if answer.startswith(formatted_prompt):
                answer = answer[len(formatted_prompt):].strip()
            if not answer:
                answer = "(The model returned an empty response.)"

            self.root.after(
                0,
                lambda: self._generation_success(chat_id, request_id, answer),
            )

        except Exception:
            error = traceback.format_exc()
            print("\n[GENERATION ERROR]\n" + error, flush=True)
            self.root.after(
                0,
                lambda: self._generation_failure(chat_id, request_id, error),
            )

    @staticmethod
    def _get_special_token_id(tokenizer, token):
        try:
            if callable(getattr(tokenizer, "token_to_id", None)):
                return tokenizer.token_to_id(token)
            if callable(getattr(tokenizer, "convert_tokens_to_ids", None)):
                result = tokenizer.convert_tokens_to_ids(token)
                return result if isinstance(result, int) and result >= 0 else None
            if callable(getattr(tokenizer, "get_vocab", None)):
                return tokenizer.get_vocab().get(token)
        except Exception:
            pass
        return None

    @staticmethod
    def _get_context_size(config, metadata):
        names = (
            "context_size", "block_size", "max_seq_len",
            "max_position_embeddings", "n_positions", "context_length",
        )
        for source in (config, metadata):
            for name in names:
                if isinstance(source, dict):
                    value = source.get(name)
                else:
                    value = getattr(source, name, None) if source is not None else None
                if isinstance(value, int) and value > 0:
                    return value
        return 512

    def _generation_success(self, chat_id, request_id, answer):
        if request_id != self.generation_id:
            return
        if chat_id in self.chats:
            self.chats[chat_id]["messages"].append({
                "role": "assistant",
                "text": answer,
                "time": datetime.now().strftime("%H:%M"),
            })
        if self.current_chat_id == chat_id:
            self.render_messages()
        self._finish_generation("Ready.")

    def _generation_failure(self, chat_id, request_id, error):
        if request_id != self.generation_id:
            return
        if chat_id in self.chats:
            self.chats[chat_id]["messages"].append({
                "role": "error",
                "text": error[-7000:],
                "time": datetime.now().strftime("%H:%M"),
            })
        if self.current_chat_id == chat_id:
            self.render_messages()
        self._finish_generation("Generation failed.")

    def _finish_generation(self, status):
        self.chat_busy = False
        if self.send_button.winfo_exists():
            self.send_button.configure(state="normal", text="Send  ➤")
        self.status_var.set(status)
        self.chat_input.focus_set()

    # ---------------------------------------------------------
    # Settings and themes
    # ---------------------------------------------------------

    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("510x610")
        win.configure(bg=self.c["bg"])

        outer = tk.Frame(win, bg=self.c["bg"])
        outer.pack(fill="both", expand=True, padx=20, pady=18)

        self.label(
            outer, "Settings", self.c["fg"], ("Segoe UI", 21, "bold"),
            bg=self.c["bg"],
        ).pack(anchor="w")

        self.label(
            outer, "Appearance and generation controls",
            self.c["muted"], FONT, bg=self.c["bg"],
        ).pack(anchor="w", pady=(4, 15))

        card = self.panel(outer)
        card.pack(fill="x", pady=(0, 12))

        self.label(
            card, "THEME", self.c["secondary"], FONT_SMALL,
            bg=self.c["panel"],
        ).pack(anchor="w", padx=14, pady=(12, 4))

        theme_var = tk.StringVar(value=self.theme_name)
        theme_box = ttk.Combobox(
            card, textvariable=theme_var, values=list(THEMES),
            state="readonly",
        )
        theme_box.pack(fill="x", padx=14, pady=(0, 12))
        theme_box.bind(
            "<<ComboboxSelected>>",
            lambda _: self.apply_theme(theme_var.get()),
        )

        generation = self.panel(outer)
        generation.pack(fill="x", pady=(0, 12))

        self.label(
            generation, "GENERATION", self.c["secondary"], FONT_SMALL,
            bg=self.c["panel"],
        ).pack(anchor="w", padx=14, pady=(12, 6))

        controls = [
            ("Max new tokens", self.max_tokens, 16, 512, 16),
            ("Temperature", self.temperature, 0.1, 1.5, 0.1),
            ("Top-p", self.top_p, 0.1, 1.0, 0.05),
            ("Top-k", self.top_k, 0, 100, 1),
        ]

        for title, variable, low, high, resolution in controls:
            row = tk.Frame(generation, bg=self.c["panel"])
            row.pack(fill="x", padx=14, pady=5)

            self.label(
                row, title, self.c["fg"], FONT_BOLD,
                bg=self.c["panel"],
            ).pack(anchor="w")

            tk.Scale(
                row, from_=low, to=high, resolution=resolution,
                orient="horizontal", variable=variable,
                bg=self.c["panel"], fg=self.c["fg"],
                troughcolor=self.c["border"],
                activebackground=self.c["accent"],
                highlightthickness=0, bd=0, showvalue=True,
            ).pack(fill="x")

        files = self.panel(outer)
        files.pack(fill="x", pady=(0, 12))

        self.label(
            files, "TOKENIZER", self.c["secondary"], FONT_SMALL,
            bg=self.c["panel"],
        ).pack(anchor="w", padx=14, pady=(12, 5))

        self.label(
            files, str(self.tokenizer_path), self.c["muted"],
            FONT_SMALL, bg=self.c["panel"], wraplength=440,
            justify="left",
        ).pack(anchor="w", padx=14, pady=(0, 8))

        self.button(
            files, "Change tokenizer", self.choose_tokenizer
        ).pack(anchor="w", padx=14, pady=(0, 12))

        self.button(
            outer, "Unload model", self.unload_model
        ).pack(side="left")

        self.button(
            outer, "Done", win.destroy, accent=True
        ).pack(side="right")

    def apply_theme(self, name):
        if name not in THEMES:
            return
        self.theme_name = name
        self.c = dict(THEMES[name])
        self._rebuild_ui()

    def _rebuild_ui(self):
        # Keep chat state and loaded model intact; rebuild only the widgets.
        for child in self.root.winfo_children():
            child.destroy()
        self._configure_style()
        self._build_ui()
        self.refresh_chat_list()
        self.render_messages()
        self.model_label.configure(
            text=(
                f"{self.loaded_checkpoint.name} · {self.loaded_device}"
                if self.loaded_checkpoint else "No model loaded"
            )
        )
        self.status_var.set(f"{self.theme_name} theme applied.")

    # ---------------------------------------------------------
    # Shutdown
    # ---------------------------------------------------------

    def close(self):
        self.load_generation += 1
        self.generation_id += 1
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    OrangeGlasses().run()