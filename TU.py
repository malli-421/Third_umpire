#!/usr/bin/env python3
import sys, os, time, csv, threading
from datetime import datetime
import cv2
import torch
from ultralytics import YOLO
from thop import profile
import numpy as np
from matplotlib.patches import FancyBboxPatch

from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QPushButton, QLineEdit, QStackedWidget, QGridLayout, QFrame,
    QCheckBox, QComboBox, QStyle, QToolButton, QSizePolicy
)
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl, QTimer
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtMultimediaWidgets import QVideoWidget

#matplotlib for live bar chart
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import calendar
from matplotlib.patches import Circle, Wedge
from matplotlib.patches import Rectangle
from matplotlib import cm


# ============================
# Styles
# ============================
BIG_BUTTON_STYLE = """
    QPushButton {
        font-size: 28px;
        font-weight: bold;
        padding: 16px 32px;
        min-width: 240px;
        color: #ffffff;
        background-color: #2196F3;
        border-radius: 20px;
        border: 2px solid #64B5F6;
    }
    QPushButton:hover {
        background-color: #1976D2;
        border: 2px solid #BBDEFB;
    }
"""
BIG_INPUT_STYLE = """
    QLineEdit {
        font-size: 24px;
        padding: 10px;
        min-height: 40px;
        border-radius: 12px;
        border: 2px solid #00e5ff;
        background-color: rgba(0,0,0,0.5);
        color: white;
    }
    QLabel {
        font-size: 24px;
        color: white;
    }
"""
BIG_LABEL_STYLE = """
    QLabel {
        font-size: 20px;
        font-weight: bold;
        color: #00e5ff;
        background-color: rgba(0,0,0,0.6);
        border-radius: 8px;
        padding: 6px;
    }
"""

# ============================
# Global State
# ============================
frames = []
running = True
frame_lock = threading.Lock()

SAVE_DIR = "recordings"
os.makedirs(SAVE_DIR, exist_ok=True)
RECORD_INTERVAL = 60
fps = 15.0
video_writers = {}
last_record_time = {}

# ============================
# Recording helpers
# ============================
def get_camera_folder(cam_index, cam_name):
    today = datetime.now().strftime("%Y-%m-%d")
    cam_folder = os.path.join(SAVE_DIR, today, cam_name)
    os.makedirs(cam_folder, exist_ok=True)
    return cam_folder

def create_writer(cam_index, cam_name, frame_shape):
    now = datetime.now().strftime("%H%M%S")
    cam_folder = get_camera_folder(cam_index, cam_name)
    filename = os.path.join(cam_folder, f"{cam_name}_{now}.mp4")
    h, w = frame_shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(filename, fourcc, fps, (w, h))
    if not writer.isOpened():
        print(f"[ERROR] Could not open writer for {filename}")
        video_writers[cam_index] = None
        return
    video_writers[cam_index] = writer
    last_record_time[cam_index] = time.time()
    print(f"[INFO] Recording started: {filename}")

def record_frame(cam_index, cam_name, frame):
    if cam_index not in video_writers or video_writers[cam_index] is None:
        create_writer(cam_index, cam_name, frame.shape)
    if cam_index not in video_writers or video_writers[cam_index] is None:
        return
    if time.time() - last_record_time[cam_index] >= RECORD_INTERVAL:
        video_writers[cam_index].release()
        create_writer(cam_index, cam_name, frame.shape)
    video_writers[cam_index].write(frame)

def capture_camera(index, url, cam_name="Cam"):
    global frames, running
    while running:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            time.sleep(2); continue
        while running and cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            with frame_lock:
                frames[index] = frame
            record_frame(index, cam_name, frame)
        cap.release(); time.sleep(1)

# ============================
# GPU / Performance Monitor
# ============================
def gpu_monitor(stop_event, interval=5):
    while not stop_event.is_set():
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated(0) / 1024**2
            reserved = torch.cuda.memory_reserved(0) / 1024**2
            print(f"[GPU] Allocated: {allocated:.2f} MB | Reserved: {reserved:.2f} MB")
        time.sleep(interval)

gpu_stop_event = threading.Event()
gpu_thread = threading.Thread(target=gpu_monitor, args=(gpu_stop_event,))
gpu_thread.start()

# ============================
# Crowd Density Worker
# ============================
class CrowdDensityWorker(QThread):
    count_updated = pyqtSignal(int, str, list)
    def __init__(self, urls, cam_names):
        super().__init__()
        self.urls, self.cam_names = urls, cam_names
        self.running = True
        self.MIN_THRESHOLD, self.MAX_THRESHOLD = 0, 20
        self.CSV_FILE = "alerts_log.csv"
        if not os.path.exists(self.CSV_FILE):
            with open(self.CSV_FILE, "w", newline="") as f:
                csv.writer(f).writerow(["Timestamp", "Global Count", "Status"])

        self.model = YOLO("yolov8m.pt")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        dummy_input = torch.randn(1, 3, 640, 640).to(self.device)
        macs, _ = profile(self.model.model, inputs=(dummy_input,), verbose=False)
        self.ops_per_inference = macs * 2

        self.last_detections = {i: [] for i in range(len(urls))}
        self.frame_counters = {i: 0 for i in range(len(urls))}
        self.last_update_time = time.time()
        self.inference_counter = 0
        self.last_perf_time = time.time()

    def log_alert(self, count, status):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.CSV_FILE, "a", newline="") as f:
            csv.writer(f).writerow([ts, count, status])

    def detect_people(self, frame, cam_index):
        results = self.model(frame, classes=[0], conf=0.35, iou=0.45, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy() if len(results[0].boxes) > 0 else []
        self.last_detections[cam_index] = boxes
        self.inference_counter += 1
        return boxes

    def run(self):
        global frames
        while self.running:
            with frame_lock:
                ready = all(frames[i] is not None for i in range(len(self.urls)))
                current_frames = [frames[i] for i in range(len(self.urls))] if ready else None
            if ready:
                all_counts = []
                for i, frame in enumerate(current_frames):
                    self.frame_counters[i]+=1
                    if self.frame_counters[i] % 5 == 0:
                        boxes = self.detect_people(frame, i)
                    else:
                        boxes = self.last_detections[i]
                    all_counts.append(len(boxes))

                if time.time()-self.last_update_time >= 5:
                    global_count = sum(all_counts)
                    self.last_update_time = time.time()
                    if global_count < self.MIN_THRESHOLD: status=f"Below Minimum ({self.MIN_THRESHOLD})"
                    elif global_count > self.MAX_THRESHOLD: status=f"Above Maximum ({self.MAX_THRESHOLD})"
                    else: status="Within Range"
                    self.log_alert(global_count,status)
                    self.count_updated.emit(global_count,status,self.cam_names)

                now = time.time()
                if now - self.last_perf_time >= 1.0:
                    inferences_last_sec = self.inference_counter
                    ops_total = inferences_last_sec * self.ops_per_inference
                    tops = ops_total / 1e12
                    print(f"[PERF] Device={self.device}, FPS={inferences_last_sec}, OPS/s={ops_total:.2e}, TOPS={tops:.3f}")
                    self.inference_counter = 0
                    self.last_perf_time = now
            time.sleep(0.05)

# ============================
# Intro Screen
# ============================
class WelcomeScreen(QWidget):
    def __init__(self, stacked):
        super().__init__()
        self.stacked = stacked
        layout = QVBoxLayout(self)

        self.video_widget = QVideoWidget()
        layout.addWidget(self.video_widget)

        self.player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.player.setAudioOutput(self.audio_output)
        self.player.setVideoOutput(self.video_widget)

        intro_path = os.path.join(os.getcwd(), "intro.mp4")
        if os.path.exists(intro_path):
            self.player.setSource(QUrl.fromLocalFile(intro_path))
            self.player.mediaStatusChanged.connect(self.on_media_status)
            self.window().showFullScreen()
            self.player.play()
        else:
            print("[WARN] intro.mp4 not found, skipping video")
            self.stacked.setCurrentIndex(1)

    def on_media_status(self, status):
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.window().showNormal()
            self.stacked.setCurrentIndex(1)

# ============================
# Other UI Screens
# ============================
class ConfigScreen(QWidget):
    def __init__(self, stacked):
        super().__init__(); self.stacked=stacked
        layout=QVBoxLayout()
        self.ip=QLineEdit("172.16.0.95"); self.user=QLineEdit("")
        self.pw=QLineEdit("SemiCore@2025"); self.pw.setEchoMode(QLineEdit.EchoMode.Password)
        eye_btn = QToolButton(self.pw)
        eye_btn.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_DesktopIcon))
        eye_btn.setCheckable(True)
        eye_btn.setStyleSheet("border: none; padding: 5px;")
        eye_btn.toggled.connect(lambda checked: (
            self.pw.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password),
            eye_btn.setIcon(self.style().standardIcon(
                QStyle.StandardPixmap.SP_DialogCloseButton if checked else QStyle.StandardPixmap.SP_DesktopIcon
            ))
        ))
        pw_layout = QHBoxLayout(); pw_layout.addWidget(self.pw); pw_layout.addWidget(eye_btn)
        pw_container = QWidget(); pw_container.setLayout(pw_layout)
        for w in [self.ip,self.user,self.pw]: w.setStyleSheet(BIG_INPUT_STYLE)
        def styled_lbl(txt): 
            l=QLabel(txt); l.setStyleSheet("font-size:24px; color:#E3F2FD;"); return l
        layout.addWidget(styled_lbl("IP Address:")); layout.addWidget(self.ip)
        layout.addWidget(styled_lbl("Username:")); layout.addWidget(self.user)
        layout.addWidget(styled_lbl("Password:")); layout.addWidget(pw_container)
        self.brand=QComboBox(); self.brand.addItems([
            "Hikvision","Dahua/CP Plus","Uniview","Honeywell",
            "Axis","Bosch","Samsung Hanwha"
        ])
        layout.addWidget(styled_lbl("DVR Brand:")); layout.addWidget(self.brand)
        btn=QPushButton("Next"); btn.setStyleSheet(BIG_BUTTON_STYLE); btn.clicked.connect(self.next)
        layout.addWidget(btn,alignment=Qt.AlignmentFlag.AlignCenter)
        self.setLayout(layout)

    def next(self):
        global frames
        ip,user,pw,brand = self.ip.text(),self.user.text(),self.pw.text(),self.brand.currentText()
        chans = list(range(1,13))
        urls,cams=[],[]
        for ch in chans:
            if brand=="Hikvision":
                url=f"rtsp://{user}:{pw}@{ip}:554/Streaming/Channels/{ch*100+1}?tcp"
            elif brand=="Dahua/CP Plus":
                url=f"rtsp://{user}:{pw}@{ip}:554/cam/realmonitor?channel={ch}&subtype=0"
            else: continue
            cap=cv2.VideoCapture(url,cv2.CAP_FFMPEG)
            start=time.time()
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    urls.append(url); cams.append(f"Cam{ch}")
            cap.release()
            if time.time()-start > 2: continue
        if not urls: return
        frames=[None]*len(urls)
        for i,url in enumerate(urls):
            threading.Thread(target=capture_camera,args=(i,url,cams[i]),daemon=True).start()
        self.stacked.active_urls,self.stacked.cam_names=urls,cams
        self.stacked.setCurrentIndex(2)

class CameraWidget(QFrame):
    def __init__(self, cam_index, cam_name, selectable=False):
        super().__init__()
        self.setStyleSheet("QFrame {background: #1e1e1e; border-radius: 12px; border: 2px solid #444;}")
        self.label_video = QLabel("No Feed")
        self.label_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_video.setStyleSheet("background: black; border-radius: 12px;")
        self.label_video.setScaledContents(True)
        bar = QHBoxLayout()
        self.label_text = QLabel(cam_name); self.label_text.setStyleSheet(BIG_LABEL_STYLE)
        bar.addWidget(self.label_text); bar.addStretch(1)
        self.checkbox=None
        if selectable:
            self.checkbox=QCheckBox()
            self.checkbox.setStyleSheet("QCheckBox::indicator{width:24px;height:24px;border:2px solid white;} QCheckBox::indicator:checked{background:lime;}")
            bar.addWidget(self.checkbox)
        layout=QVBoxLayout(); layout.addLayout(bar); layout.addWidget(self.label_video); self.setLayout(layout)

class VideoGridScreen(QWidget):
    def __init__(self, stacked, selectable=False):
        super().__init__(); self.stacked=stacked; self.selectable=selectable
        self.cameras=[]; self.grid=QGridLayout(); layout=QVBoxLayout(); layout.addLayout(self.grid); self.setLayout(layout); self.timer=self.startTimer(100)
    def showEvent(self,e):
        global frames
        if not self.cameras:
            cols=2 if len(frames)<=4 else 3
            for i,cam in enumerate(self.stacked.cam_names):
                cw=CameraWidget(i,cam,selectable=self.selectable)
                self.cameras.append(cw); row,col=divmod(i,cols); self.grid.addWidget(cw,row,col)
    def timerEvent(self,e):
        global frames
        with frame_lock:
            for i,frame in enumerate(frames):
                if frame is not None and i<len(self.cameras):
                    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); h,w,ch=rgb.shape
                    qimg=QImage(rgb.data,w,h,ch*w,QImage.Format.Format_RGB888)
                    pixmap=QPixmap.fromImage(qimg)
                    self.cameras[i].label_video.setPixmap(
                        pixmap.scaled(
                            self.cameras[i].label_video.size(),
                            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                            Qt.TransformationMode.SmoothTransformation
                        )
                    )

class LiveViewScreen(VideoGridScreen):
    def __init__(self, stacked):
        super().__init__(stacked,selectable=False)
        controls=QHBoxLayout(); btn=QPushButton("Next"); btn.setStyleSheet(BIG_BUTTON_STYLE); btn.clicked.connect(lambda:stacked.setCurrentIndex(3))
        controls.addStretch(); controls.addWidget(btn); self.layout().addLayout(controls)

class MLSelectScreen(QWidget):
    def __init__(self, stacked):
        super().__init__()
        layout=QVBoxLayout(); lbl=QLabel("ML Models"); lbl.setStyleSheet("font-size:48px;font-weight:bold;color:#90CAF9;"); lbl.setAlignment(Qt.AlignmentFlag.AlignCenter); layout.addWidget(lbl)
        for name,idx in [("Crowd Density",4),("In / Out",5),("Heatmap",6)]:
            b=QPushButton(name); b.setStyleSheet(BIG_BUTTON_STYLE); b.clicked.connect(lambda _,x=idx:stacked.setCurrentIndex(x)); layout.addWidget(b,alignment=Qt.AlignmentFlag.AlignCenter)
        self.setLayout(layout)

class SelectableVideoGridScreen(VideoGridScreen):
    def __init__(self, stacked, model_name):
        super().__init__(stacked,selectable=True); self.model_name=model_name
        title=QLabel(model_name); title.setAlignment(Qt.AlignmentFlag.AlignCenter); title.setStyleSheet("font-size:32px;color:#BBDEFB;"); self.layout().insertWidget(0,title)
        footer=QHBoxLayout(); back=QPushButton("Back"); back.setStyleSheet(BIG_BUTTON_STYLE); back.clicked.connect(lambda:stacked.setCurrentIndex(3))
        run=QPushButton("Run Analytics"); run.setStyleSheet(BIG_BUTTON_STYLE); run.clicked.connect(self.run_analytics); footer.addWidget(back); footer.addStretch(); footer.addWidget(run); self.layout().addLayout(footer)
    def get_selected(self): return [i for i,cw in enumerate(self.cameras) if cw.checkbox and cw.checkbox.isChecked()]
    def run_analytics(self):
        sel=self.get_selected(); urls=[self.stacked.active_urls[i] for i in sel]; cams=[self.stacked.cam_names[i] for i in sel]
        if self.model_name=="Crowd Density":
            self.stacked.start_crowd_density(urls,cams)
            self.stacked.setCurrentIndex(5)

# ============================
# Crowd Density Result Screen (with Run Analytics Button)
# ============================
class CrowdDensityResultScreen(QWidget):
    def __init__(self, stacked=None):
        super().__init__(); layout=QVBoxLayout()
        self.stacked = stacked

        self.lbl_count=QLabel("Global Count: -")
        self.lbl_status=QLabel("Status: -")
        self.lbl_cams=QLabel("Running on: -")

        for l in [self.lbl_count,self.lbl_status,self.lbl_cams]:
            l.setStyleSheet("font-size:36px;font-weight:bold;color:white;"
                            "background:rgba(255,255,255,0.1);padding:10px;border-radius:12px;")
            l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(l)

        # ✅ Run Analytics button
        self.btn_run = QPushButton("Run Analytics")
        self.btn_run.setStyleSheet(BIG_BUTTON_STYLE)
        self.btn_run.clicked.connect(self.on_run_clicked)
        layout.addWidget(self.btn_run, alignment=Qt.AlignmentFlag.AlignCenter)

        self.setLayout(layout)

    def update_info(self,count,status,cams):
        self.lbl_count.setText(f"Global Count: {count}")
        self.lbl_status.setText(f"Status: {status}")
        self.lbl_cams.setText("Running on: "+", ".join(cams))
        if "Within" in status:
            self.lbl_status.setStyleSheet("font-size:36px;font-weight:bold;color:#4CAF50;")
        elif "Above" in status:
            self.lbl_status.setStyleSheet("font-size:36px;font-weight:bold;color:#F44336;")
        else:
            self.lbl_status.setStyleSheet("font-size:36px;font-weight:bold;color:#FFEB3B;")

    def on_run_clicked(self):
        print("[UI] Run Analytics clicked on Result Screen")
        if self.stacked:
            self.stacked.setCurrentIndex(8)  # ✅ go to new AnalyticsRunScreen

# ============================
# New Analytics Run Screen with Real-Time Bar Graph
# ============================
from PyQt6.QtWidgets import QFrame, QVBoxLayout, QLabel, QWidget, QHBoxLayout
from PyQt6.QtCore import Qt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import csv, os, calendar
from datetime import datetime

class AnalyticsRunScreen(QWidget):
    def __init__(self, stacked):
        super().__init__()
        self.stacked = stacked

        main_layout = QHBoxLayout()
        main_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # ==== Timeline Card ====
        timeline_card = QFrame()
        timeline_card.setStyleSheet("""
            QFrame {
                background-color: rgba(255,255,255,0.05);
                border-radius: 15px;
                border: 2px solid #64B5F6;
            }
        """)
        tl_layout = QVBoxLayout()
        title1 = QLabel("📊 Analytics")
        title1.setStyleSheet("font-size:28px; font-weight:bold; color:#90CAF9;")
        title1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tl_layout.addWidget(title1)

        self.fig1 = Figure(figsize=(5,4), facecolor="#0f2027")
        self.canvas1 = FigureCanvas(self.fig1)
        tl_layout.addWidget(self.canvas1, alignment=Qt.AlignmentFlag.AlignCenter)
        timeline_card.setLayout(tl_layout)

        # ==== Calendar Card ====
        calendar_card = QFrame()
        calendar_card.setStyleSheet("""
            QFrame {
                background-color: rgba(255,255,255,0.05);
                border-radius: 15px;
                border: 2px solid #90CAF9;
            }
        """)
        cal_layout = QVBoxLayout()
        title2 = QLabel("📅 Daily Max Calendar")
        title2.setStyleSheet("font-size:28px; font-weight:bold; color:#90CAF9;")
        title2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cal_layout.addWidget(title2)

        self.fig2 = Figure(figsize=(5,4), facecolor="#0f2027")
        self.canvas2 = FigureCanvas(self.fig2)
        cal_layout.addWidget(self.canvas2, alignment=Qt.AlignmentFlag.AlignCenter)
        calendar_card.setLayout(cal_layout)

        # Add both cards centered
        main_layout.addWidget(timeline_card, alignment=Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(calendar_card, alignment=Qt.AlignmentFlag.AlignCenter)

        self.setLayout(main_layout)

        # Timer refresh
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_graphs)
        self.timer.start(5000)
        self.update_graphs()

    # --- Timeline chart ---
    def draw_timeline(self, ax, timestamps, counts):
        ax.clear()
        if not counts:
            return

        timestamps, counts = timestamps[-12:], counts[-12:]
        max_val = max(counts)

        colors = cm.viridis(np.linspace(0.3, 0.9, len(counts)))
        self.bars = ax.bar(range(len(counts)), counts,
                           color=colors, edgecolor="none", alpha=0.9, picker=True)

        for i, bar in enumerate(self.bars):
            ax.bar(bar.get_x(), counts[i],
                   width=bar.get_width(),
                   color="black", alpha=0.25,
                   zorder=0)

        peak_idx = counts.index(max_val)
        self.bars[peak_idx].set_color("#FFEB3B")
        ax.text(peak_idx, max_val + 0.5, str(max_val),
                ha="center", va="bottom",
                fontsize=10, color="white", weight="bold")

        ax.set_xlim(-0.5, len(counts) - 0.5)
        ax.set_xticks(range(len(timestamps)))
        ax.set_xticklabels([t.strftime("%H:%M") for t in timestamps],
                           rotation=45, fontsize=8, color="white")
        ax.set_ylim(0, max_val * 1.2)
        ax.tick_params(axis="y", colors="white", labelsize=9)
        ax.set_title("Recent Counts", fontsize=16,
                     color="#E3F2FD", weight="bold")
        ax.set_facecolor("#1B2735")
        ax.grid(True, linestyle="--", alpha=0.3, color="white")

        self.bar_times = timestamps  # full datetime objects
        self.canvas1.mpl_connect("pick_event", self.on_bar_click)

    # --- Calendar chart ---
    def draw_calendar(self, ax, year, month, daily_max):
        cal = calendar.Calendar(firstweekday=0)
        month_days = list(cal.itermonthdays(year, month))
        weeks = [month_days[i:i+7] for i in range(0, len(month_days), 7)]

        ax.clear()
        ax.set_facecolor("#1B2735")
        ax.axis("off")
        global_max = max(daily_max.values()) if daily_max else 1

        days_abbr = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        for col, name in enumerate(days_abbr):
            ax.text(col, 0, name, ha="center", va="center",
                    fontsize=10, color="#BBDEFB", weight="bold")

        for row, week in enumerate(weeks, start=1):
            for col, day in enumerate(week):
                x, y = col, row
                if day == 0:
                    rect = Rectangle((x-0.5, -y-0.5), 1, 1,
                                     facecolor="#37474F", edgecolor="#455A64")
                    ax.add_patch(rect)
                    continue
                date_str = f"{year}-{month:02d}-{day:02d}"
                val = daily_max.get(date_str, 0)
                frac = val / global_max if global_max > 0 else 0
                color = (0.26, 0.58, 0.95, 0.25 + 0.7*frac)
                rect = Rectangle((x-0.5, -y-0.5), 1, 1,
                                 facecolor=color, edgecolor="#90A4AE", lw=1.2)
                ax.add_patch(rect)
                ax.text(x-0.45, -y+0.35, str(day),
                        ha="left", va="top", fontsize=8,
                        color="white", weight="bold")
                if val > 0:
                    ax.text(x, -y, str(val),
                            ha="center", va="center", fontsize=9,
                            color="white", weight="bold")
        ax.set_xlim(-0.5, 6.5)
        ax.set_ylim(-len(weeks)-0.5, 0.5)

    # --- Handle bar click ---
    def on_bar_click(self, event):
        bar = event.artist
        if not isinstance(bar, Rectangle):
            return
        try:
            idx = list(self.bars).index(bar)
        except ValueError:
            return

        ts_obj = self.bar_times[idx]  # ✅ full datetime (with date)
        print(f"[UI] Clicked bar at {ts_obj}")

        cams = self.stacked.cam_names
        playback = PlaybackScreen(self.stacked, cams, ts_obj)
        self.stacked.addWidget(playback)
        self.stacked.setCurrentWidget(playback)

    # --- Update ---
    def update_graphs(self):
        if not os.path.exists("alerts_log.csv"):
            return

        raw_timestamps, raw_counts = [], []
        with open("alerts_log.csv", "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ts = datetime.strptime(row["Timestamp"], "%Y-%m-%d %H:%M:%S")
                    raw_timestamps.append(ts)
                    raw_counts.append(int(row["Global Count"]))
                except:
                    continue
        if not raw_timestamps:
            return

        per_minute = {}
        for ts, count in zip(raw_timestamps, raw_counts):
            minute = ts.replace(second=0)
            if minute not in per_minute or count > per_minute[minute]:
                per_minute[minute] = count

        minutes_sorted = sorted(per_minute.keys())
        counts = [per_minute[m] for m in minutes_sorted]

        # --- Timeline ---
        self.fig1.clear()
        ax1 = self.fig1.add_subplot(111, facecolor="#203a43")
        self.draw_timeline(ax1, minutes_sorted, counts)
        self.canvas1.draw()

        # --- Calendar ---
        daily_max = {}
        for m, val in per_minute.items():
            day = m.strftime("%Y-%m-%d")
            if day not in daily_max or val > daily_max[day]:
                daily_max[day] = val
        last_date = minutes_sorted[-1]
        self.fig2.clear()
        ax2 = self.fig2.add_subplot(111)
        self.draw_calendar(ax2, last_date.year, last_date.month, daily_max)
        self.canvas2.draw()


        
class PlaybackScreen(QWidget):
    def __init__(self, stacked, cams, timestamp):
        super().__init__()
        self.stacked = stacked
        self.cams = cams
        self.timestamp = timestamp

        layout = QVBoxLayout()

        # --- Adaptive Grid for videos ---
        grid = QGridLayout()
        num_cams = len(cams)
        cols = 3 if num_cams > 4 else 2
        rows = (num_cams + cols - 1) // cols

        self.players = []
        self.video_widgets = []

        for i, cam in enumerate(cams):
            vw = QVideoWidget()
            vw.setStyleSheet("background:black; border:2px solid #64B5F6; border-radius:10px;")
            vw.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

            player = QMediaPlayer()
            ao = QAudioOutput()
            player.setAudioOutput(ao)
            player.setVideoOutput(vw)

            self.players.append(player)
            self.video_widgets.append(vw)

            r, c = divmod(i, cols)
            grid.addWidget(vw, r, c)

            # Find clip for this timestamp
            clip = self.find_clip_for_cam(cam, timestamp)
            if clip:
                player.setSource(QUrl.fromLocalFile(clip))
                player.setPosition((timestamp.second % 60) * 1000)  # jump to second
                player.play()
            else:
                print(f"[WARN] No clip found for {cam} at {timestamp}")

            # --- Add click handler to open popup ---
            vw.mousePressEvent = lambda event, clip=clip: self.open_single_camera(clip)

        layout.addLayout(grid)

        # --- Footer: Back + Timestamp ---
        footer = QHBoxLayout()
        back_btn = QPushButton("⬅ Back")
        back_btn.setStyleSheet(BIG_BUTTON_STYLE)
        back_btn.clicked.connect(lambda: self.stacked.setCurrentIndex(8))  # back to AnalyticsRunScreen
        footer.addWidget(back_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        lbl = QLabel(f"🎥 Playback at {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        lbl.setStyleSheet("font-size: 22px; font-weight: bold; color: #90CAF9;")
        footer.addWidget(lbl, alignment=Qt.AlignmentFlag.AlignCenter)

        layout.addLayout(footer)
        self.setLayout(layout)

    def open_single_camera(self, clip):
        """Open selected camera in popup with controls."""
        if clip:
            dlg = SingleCameraPlayer(clip, self)
            dlg.exec()
        else:
            print("[WARN] No clip available for single camera view")

    def find_clip_for_cam(self, cam_name, timestamp):
        """Return last finalized clip path for cam before timestamp."""
        cam_folder = os.path.join("recordings", timestamp.strftime("%Y-%m-%d"), cam_name)
        if not os.path.exists(cam_folder):
            return None

        clips = []
        for f in os.listdir(cam_folder):
            if f.endswith(".mp4") and f.startswith(cam_name + "_"):
                try:
                    ftime = datetime.strptime(f.split("_")[1].split(".")[0], "%H%M%S")
                    fdatetime = datetime.combine(timestamp.date(), ftime.time())
                    clips.append((fdatetime, f))
                except Exception:
                    continue

        if not clips:
            return None

        clips.sort(key=lambda x: x[0])
        finalized = clips[:-1] if len(clips) > 1 else []

        candidate = None
        for ftime, fname in finalized:
            if ftime <= timestamp:
                candidate = os.path.join(cam_folder, fname)

        return candidate

        
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QSlider, QStyle, QSizePolicy
)
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtCore import Qt, QUrl, QTime


class SingleCameraPlayer(QDialog):
    def __init__(self, clip_path, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Single Camera Playback")
        self.setModal(True)
        self.resize(800, 600)  # popup size
        self.setStyleSheet("""
            QDialog {
                background-color: #0f2027;
            }
            QLabel {
                color: #E3F2FD;
                font-size: 14px;
            }
            QPushButton {
                font-size: 16px;
                font-weight: bold;
                padding: 6px 12px;
                color: white;
                background-color: #2196F3;
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #64B5F6;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                width: 12px;
                background: #2196F3;
                border-radius: 6px;
                margin: -4px 0;
            }
        """)

        # ---- Video player setup ----
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput()
        self.player.setAudioOutput(self.audio)

        self.video_widget = QVideoWidget()
        self.player.setVideoOutput(self.video_widget)

        # ---- Slider + Time labels ----
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self.player.setPosition)

        self.lbl_time = QLabel("00:00:00 / 00:00:00")
        self.lbl_time.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # ---- Playback buttons ----
        btn_play = QPushButton("▶ Play")
        btn_pause = QPushButton("⏸ Pause")
        btn_stop = QPushButton("⏹ Stop")
        btn_back = QPushButton("⏪ -10s")
        btn_fwd = QPushButton("⏩ +10s")

        btn_play.clicked.connect(self.player.play)
        btn_pause.clicked.connect(self.player.pause)
        btn_stop.clicked.connect(self.player.stop)
        btn_back.clicked.connect(lambda: self.seek_relative(-10000))
        btn_fwd.clicked.connect(lambda: self.seek_relative(10000))

        controls = QHBoxLayout()
        controls.addWidget(btn_back)
        controls.addWidget(btn_play)
        controls.addWidget(btn_pause)
        controls.addWidget(btn_stop)
        controls.addWidget(btn_fwd)

        # ---- Layout ----
        layout = QVBoxLayout()
        layout.addWidget(self.video_widget)
        layout.addWidget(self.slider)
        layout.addWidget(self.lbl_time)
        layout.addLayout(controls)
        self.setLayout(layout)

        # ---- Signals ----
        self.player.positionChanged.connect(self.update_slider)
        self.player.durationChanged.connect(self.update_duration)

        # ---- Load clip ----
        if clip_path:
            self.player.setSource(QUrl.fromLocalFile(clip_path))
            self.player.play()

    # --- Helpers ---
    def seek_relative(self, ms):
        new_pos = max(0, self.player.position() + ms)
        self.player.setPosition(new_pos)

    def update_slider(self, pos):
        self.slider.setValue(pos)
        duration = self.player.duration()
        if duration > 0:
            current = QTime(0, 0, 0).addMSecs(pos)
            total = QTime(0, 0, 0).addMSecs(duration)
            self.lbl_time.setText(f"{current.toString('hh:mm:ss')} / {total.toString('hh:mm:ss')}")

    def update_duration(self, duration):
        self.slider.setRange(0, duration)

# =====================================
# Main Application
# =====================================
class MainApp(QStackedWidget):
    def __init__(self):
        super().__init__(); self.active_urls=[]; self.cam_names=[]; self.worker=None
        self.addWidget(WelcomeScreen(self))
        self.addWidget(ConfigScreen(self))
        self.addWidget(LiveViewScreen(self))
        self.addWidget(MLSelectScreen(self))
        self.addWidget(SelectableVideoGridScreen(self,"Crowd Density"))
        self.result_screen=CrowdDensityResultScreen(self); self.addWidget(self.result_screen)
        self.addWidget(SelectableVideoGridScreen(self,"In / Out"))
        self.addWidget(SelectableVideoGridScreen(self,"Heatmap"))
        self.addWidget(AnalyticsRunScreen(self))  # ✅ New Analytics screen

        self.setFixedSize(1280,720)
        self.setStyleSheet("QStackedWidget {background:qlineargradient(spread:pad,x1:0,y1:0,x2:1,y2:1, stop:0 #0f2027, stop:0.5 #203a43, stop:1 #2c5364);}")
    def start_crowd_density(self,urls,cams):
        self.worker=CrowdDensityWorker(urls,cams)
        self.worker.count_updated.connect(self.result_screen.update_info)
        self.worker.start()

if __name__=="__main__":
    try:
        app = QApplication(sys.argv)
        win = MainApp()
        win.showFullScreen()   # ✅ full screen
        sys.exit(app.exec())
    finally:
        running = False
        gpu_stop_event.set()
        gpu_thread.join()
        for i in video_writers:
            if video_writers[i] is not None:
                video_writers[i].release()

