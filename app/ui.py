import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk


class RagChatUI:
    def __init__(self, controller):
        self.controller = controller
        self.root = tk.Tk()
        self.root.title("Markdown RAG Chat")
        self.root.geometry("1100x760")

        self.db_mode = tk.StringVar(value="use")
        self.status_text = tk.StringVar(value="Database not loaded")

        self._build_layout()

    def _build_layout(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="Database mode:").pack(side="left")
        ttk.Combobox(
            top,
            textvariable=self.db_mode,
            values=["use", "new", "update"],
            state="readonly",
            width=10,
        ).pack(side="left", padx=8)

        ttk.Button(top, text="Prepare DB", command=self._prepare_db).pack(side="left")
        ttk.Label(top, textvariable=self.status_text).pack(side="left", padx=12)

        query_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        query_frame.pack(fill="x")
        ttk.Label(query_frame, text="Query:").pack(anchor="w")

        self.query_entry = tk.Text(query_frame, height=4, wrap="word")
        self.query_entry.pack(fill="x", pady=6)
        self.query_entry.bind("<Control-Return>", lambda event: self._ask())

        button_row = ttk.Frame(query_frame)
        button_row.pack(fill="x")
        ttk.Button(button_row, text="Ask", command=self._ask).pack(side="left")
        ttk.Label(button_row, text="Press Ctrl+Enter to submit").pack(side="left", padx=10)

        body = ttk.Panedwindow(self.root, orient="vertical")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        answer_frame = ttk.Labelframe(body, text="Answer")
        sources_frame = ttk.Labelframe(body, text="Retrieved Context")
        body.add(answer_frame, weight=2)
        body.add(sources_frame, weight=3)

        self.answer_box = scrolledtext.ScrolledText(answer_frame, wrap="word", height=12)
        self.answer_box.pack(fill="both", expand=True, padx=8, pady=8)

        self.sources_box = scrolledtext.ScrolledText(sources_frame, wrap="word", height=20)
        self.sources_box.pack(fill="both", expand=True, padx=8, pady=8)

    def _run_background(self, target):
        thread = threading.Thread(target=target, daemon=True)
        thread.start()

    def _prepare_db(self):
        mode = self.db_mode.get().strip()
        self.status_text.set(f"Preparing database: {mode}...")

        def task():
            try:
                result = self.controller.prepare_database(mode)
                message = (
                    f"DB ready ({result['mode']}) | files={result['files_indexed']} | "
                    f"chunks={result['chunks_indexed']} | images={result['image_chunks']}"
                )
                self.root.after(0, lambda: self.status_text.set(message))
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("Database error", str(exc)))
                self.root.after(0, lambda: self.status_text.set("Database preparation failed"))

        self._run_background(task)

    def _ask(self):
        query = self.query_entry.get("1.0", "end").strip()
        if not query:
            messagebox.showinfo("Missing query", "Enter a query first.")
            return

        self.status_text.set("Generating answer...")
        self.answer_box.delete("1.0", "end")
        self.sources_box.delete("1.0", "end")

        def task():
            try:
                result = self.controller.ask(query)
                self.root.after(0, lambda: self._show_result(result))
            except Exception as exc:
                self.root.after(0, lambda: messagebox.showerror("Query error", str(exc)))
                self.root.after(0, lambda: self.status_text.set("Query failed"))

        self._run_background(task)

    def _show_result(self, result):
        self.answer_box.insert("end", result["answer"])

        if result.get("opened_images"):
            self.answer_box.insert("end", "\n\nOpened images:\n")
            for image_path in result["opened_images"]:
                self.answer_box.insert("end", f"- {image_path}\n")

        for index, doc in enumerate(result.get("results", []), start=1):
            self.sources_box.insert("end", f"--- Result {index} ---\n")
            self.sources_box.insert("end", f"source_file: {doc.get('source_file', 'N/A')}\n")
            self.sources_box.insert("end", f"chunk_index: {doc.get('chunk_index', 'N/A')}\n")
            self.sources_box.insert("end", f"chunk_type : {doc.get('chunk_type', 'N/A')}\n")
            self.sources_box.insert("end", f"heading    : {doc.get('heading_path', 'N/A')}\n")
            if doc.get("image_summary"):
                self.sources_box.insert("end", f"image_summary: {doc['image_summary']}\n")
            self.sources_box.insert("end", "content:\n")
            self.sources_box.insert("end", f"{doc.get('page_content', '')}\n\n")

        self.status_text.set("Ready")

    def run(self):
        self.root.mainloop()


def launch_ui(controller):
    RagChatUI(controller).run()
