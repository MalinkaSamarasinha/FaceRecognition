import cv2
import face_recognition
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, messagebox
import threading
from PIL import Image, ImageTk

KNOWN_FACES_DIR = "known_faces"
SCALE = 0.25          # frame scale for detection (speed vs accuracy)
MATCH_TOLERANCE = 0.55


BG       = "#0d0f14"
PANEL    = "#13161e"
CARD     = "#1a1d27"
ACCENT   = "#00d4ff"
GREEN    = "#00ff88"
RED      = "#ff4466"
TEXT     = "#e8eaf0"
SUBTEXT  = "#6b7280"
BORDER   = "#2a2d3a"

class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FaceID — Recognition System")
        self.root.configure(bg=BG)
        self.root.geometry("1100x700")
        self.root.minsize(900, 600)

        self.running = False
        self.cap = None
        self.known_encodings = []
        self.known_names = []
        self.face_count = 0
        self.recognized_count = 0

        os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        self._build_ui()
        self._load_known_faces()


    def _build_ui(self):
        # ── TOP BAR ──
        topbar = tk.Frame(self.root, bg=PANEL, height=56)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        tk.Label(topbar, text="⬡  FaceID", font=("Courier New", 16, "bold"),
                 bg=PANEL, fg=ACCENT).pack(side="left", padx=24, pady=14)

        self.status_dot = tk.Label(topbar, text="●", font=("Arial", 10),
                                   bg=PANEL, fg=RED)
        self.status_dot.pack(side="right", padx=6, pady=14)
        self.status_label = tk.Label(topbar, text="Camera off",
                                     font=("Courier New", 10), bg=PANEL, fg=SUBTEXT)
        self.status_label.pack(side="right", padx=2, pady=14)

        # ── MAIN LAYOUT ──
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=16, pady=12)

        # Left: video feed
        left = tk.Frame(main, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        video_container = tk.Frame(left, bg=CARD, bd=0,
                                   highlightthickness=1,
                                   highlightbackground=BORDER)
        video_container.pack(fill="both", expand=True)

        self.video_label = tk.Label(video_container, bg="#0a0b10",
                                    text="▶  Press  START  to begin",
                                    font=("Courier New", 13), fg=SUBTEXT)
        self.video_label.pack(fill="both", expand=True)

        # Stats row under video
        stats = tk.Frame(left, bg=BG)
        stats.pack(fill="x", pady=(8, 0))
        self._stat_card(stats, "FACES DETECTED", "face_count_var", "0")
        self._stat_card(stats, "RECOGNIZED",     "recog_count_var", "0")
        self._stat_card(stats, "KNOWN PROFILES", "known_count_var",
                        str(len(os.listdir(KNOWN_FACES_DIR))))

        # Right: control panel
        right = tk.Frame(main, bg=BG, width=260)
        right.pack(side="right", fill="y", padx=(14, 0))
        right.pack_propagate(False)

        # Camera controls
        ctrl = tk.Frame(right, bg=CARD, padx=14, pady=14,
                        highlightthickness=1, highlightbackground=BORDER)
        ctrl.pack(fill="x")
        tk.Label(ctrl, text="CAMERA CONTROL", font=("Courier New", 9, "bold"),
                 bg=CARD, fg=SUBTEXT).pack(anchor="w", pady=(0, 10))

        self.start_btn = tk.Button(ctrl, text="▶  START CAMERA",
                                   font=("Courier New", 10, "bold"),
                                   bg=GREEN, fg="#000", activebackground="#00cc70",
                                   bd=0, relief="flat", pady=9, cursor="hand2",
                                   command=self.start_camera)
        self.start_btn.pack(fill="x", pady=(0, 6))

        self.stop_btn = tk.Button(ctrl, text="■  STOP CAMERA",
                                  font=("Courier New", 10, "bold"),
                                  bg=BORDER, fg=SUBTEXT, activebackground=CARD,
                                  bd=0, relief="flat", pady=9, cursor="hand2",
                                  state="disabled", command=self.stop_camera)
        self.stop_btn.pack(fill="x")

        # Register face
        reg = tk.Frame(right, bg=CARD, padx=14, pady=14,
                       highlightthickness=1, highlightbackground=BORDER)
        reg.pack(fill="x", pady=(12, 0))
        tk.Label(reg, text="REGISTER FACE", font=("Courier New", 9, "bold"),
                 bg=CARD, fg=SUBTEXT).pack(anchor="w", pady=(0, 10))

        tk.Label(reg, text="Name", font=("Courier New", 9),
                 bg=CARD, fg=SUBTEXT).pack(anchor="w")
        self.name_entry = tk.Entry(reg, font=("Courier New", 11),
                                   bg="#0d0f14", fg=TEXT, insertbackground=ACCENT,
                                   relief="flat", bd=0,
                                   highlightthickness=1, highlightbackground=BORDER)
        self.name_entry.pack(fill="x", ipady=7, pady=(3, 10))

        self.capture_btn = tk.Button(reg, text="◉  CAPTURE PHOTO",
                                     font=("Courier New", 10, "bold"),
                                     bg=ACCENT, fg="#000", activebackground="#00b8d9",
                                     bd=0, relief="flat", pady=9, cursor="hand2",
                                     state="disabled", command=self.capture_face)
        self.capture_btn.pack(fill="x")

        # Known faces list
        faces_panel = tk.Frame(right, bg=CARD, padx=14, pady=14,
                               highlightthickness=1, highlightbackground=BORDER)
        faces_panel.pack(fill="both", expand=True, pady=(12, 0))
        tk.Label(faces_panel, text="KNOWN PROFILES",
                 font=("Courier New", 9, "bold"), bg=CARD, fg=SUBTEXT).pack(anchor="w", pady=(0, 8))

        list_frame = tk.Frame(faces_panel, bg=CARD)
        list_frame.pack(fill="both", expand=True)

        scrollbar = tk.Scrollbar(list_frame, bg=CARD, troughcolor=BG,
                                 activebackground=ACCENT, width=6)
        scrollbar.pack(side="right", fill="y")

        self.faces_listbox = tk.Listbox(list_frame,
                                        font=("Courier New", 10),
                                        bg=CARD, fg=TEXT,
                                        selectbackground=ACCENT,
                                        selectforeground="#000",
                                        relief="flat", bd=0,
                                        activestyle="none",
                                        yscrollcommand=scrollbar.set)
        self.faces_listbox.pack(fill="both", expand=True)
        scrollbar.config(command=self.faces_listbox.yview)

        self._refresh_faces_list()

    def _stat_card(self, parent, label, var_name, initial):
        card = tk.Frame(parent, bg=CARD, padx=14, pady=10,
                        highlightthickness=1, highlightbackground=BORDER)
        card.pack(side="left", fill="x", expand=True, padx=(0, 8))
        var = tk.StringVar(value=initial)
        setattr(self, var_name, var)
        tk.Label(card, textvariable=var, font=("Courier New", 20, "bold"),
                 bg=CARD, fg=ACCENT).pack(anchor="w")
        tk.Label(card, text=label, font=("Courier New", 8),
                 bg=CARD, fg=SUBTEXT).pack(anchor="w")


    def _load_known_faces(self):
        self.known_encodings.clear()
        self.known_names.clear()
        for fname in os.listdir(KNOWN_FACES_DIR):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(KNOWN_FACES_DIR, fname)
                img  = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(img)
                if encs:
                    self.known_encodings.append(encs[0])
                    self.known_names.append(os.path.splitext(fname)[0])
        self.known_count_var.set(str(len(self.known_names)))
        self._refresh_faces_list()

    def _refresh_faces_list(self):
        if hasattr(self, "faces_listbox"):
            self.faces_listbox.delete(0, "end")
            files = [f for f in os.listdir(KNOWN_FACES_DIR)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            for f in sorted(files):
                self.faces_listbox.insert("end", f"  {os.path.splitext(f)[0]}")
            if not files:
                self.faces_listbox.insert("end", "  No profiles yet")

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.\nCheck if it's connected.")
            return
        self.running = True
        self.start_btn.config(state="disabled", bg=BORDER, fg=SUBTEXT)
        self.stop_btn.config(state="normal", bg=RED, fg=TEXT)
        self.capture_btn.config(state="normal")
        self.status_dot.config(fg=GREEN)
        self.status_label.config(text="Camera live", fg=GREEN)
        threading.Thread(target=self._video_loop, daemon=True).start()

    def stop_camera(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.start_btn.config(state="normal", bg=GREEN, fg="#000")
        self.stop_btn.config(state="disabled", bg=BORDER, fg=SUBTEXT)
        self.capture_btn.config(state="disabled")
        self.status_dot.config(fg=RED)
        self.status_label.config(text="Camera off", fg=SUBTEXT)
        self.video_label.config(image="", text="▶  Press  START  to begin",
                                font=("Courier New", 13), fg=SUBTEXT)
        self.face_count_var.set("0")
        self.recog_count_var.set("0")

    def _video_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            small  = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)
            rgb_sm = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            locs  = face_recognition.face_locations(rgb_sm)
            encs  = face_recognition.face_encodings(rgb_sm, locs)

            recognized = 0
            for enc, loc in zip(encs, locs):
                name  = "Unknown"
                color = (255, 68, 102)   # red (BGR)
                if self.known_encodings:
                    dists = face_recognition.face_distance(self.known_encodings, enc)
                    idx   = np.argmin(dists)
                    if dists[idx] < MATCH_TOLERANCE:
                        name  = self.known_names[idx]
                        color = (0, 255, 136)  # green
                        recognized += 1

                top, right, bottom, left = [int(v / SCALE) for v in loc]
                # Box
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                # Label background
                cv2.rectangle(frame, (left, bottom), (right, bottom + 28),
                              color, cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom + 20),
                            cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 0, 0), 1)

            # Update stats
            self.face_count_var.set(str(len(locs)))
            self.recog_count_var.set(str(recognized))

            # Convert to Tkinter image
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb)

            # Fit to label size
            w = self.video_label.winfo_width()  or 640
            h = self.video_label.winfo_height() or 480
            img.thumbnail((w, h), Image.LANCZOS)

            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk          # prevent GC
            self.video_label.config(image=imgtk, text="")

        if self.running:
            self.stop_camera()


    def capture_face(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Name required", "Please enter a name first.")
            return
        if not self.cap or not self.running:
            messagebox.showwarning("Camera off", "Start the camera first.")
            return

        ret, frame = self.cap.read()
        if not ret:
            messagebox.showerror("Error", "Could not grab frame.")
            return

        # Verify a face is present
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encs = face_recognition.face_encodings(rgb)
        if not encs:
            messagebox.showwarning("No face", "No face detected in the frame.\nPosition your face in the camera.")
            return

        path = os.path.join(KNOWN_FACES_DIR, f"{name}.jpg")
        cv2.imwrite(path, frame)
        messagebox.showinfo("Saved", f"✓  Profile saved for '{name}'")
        self.name_entry.delete(0, "end")
        self._load_known_faces()


if __name__ == "__main__":
    root = tk.Tk()
    app  = FaceRecognitionApp(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop_camera(), root.destroy()))
    root.mainloop()
