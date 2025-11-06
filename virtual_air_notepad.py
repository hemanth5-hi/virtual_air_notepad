"""
Virtual Air Notepad (Advanced Version with Gesture Color Palette & High Sensitivity)
Updates:
- Added visible color palette bar at the bottom of the frame.
- Users can hover the fingertip over a color box to change pen color automatically.
- Improved hand tracking sensitivity using exponential smoothing and faster recovery.
- Includes color indicators, erase tool, and all keyboard shortcuts.

Keyboard Shortcuts:
    D → Draw Mode
    E → Erase Mode
    C → Clear Canvas
    R → Red Color
    G → Green Color
    B → Blue Color
    Y → Yellow Color
    W → White Color

Dependencies:
- PyQt5==5.15.9
- PyQt5-sip==12.11.0
- opencv-python
- mediapipe
- numpy
- flask
"""

import sys
import threading
import time
import cv2
import numpy as np
import mediapipe as mp
from PyQt5 import QtCore, QtGui, QtWidgets
from flask import Flask, Response

# Configuration
CAM_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FLASK_PORT = 5000
STREAM_ENABLED = True

# Hand Tracker
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

class HandTracker:
    def __init__(self, maxHands=1, detection_conf=0.5, track_conf=0.5):
        self.hands = mp_hands.Hands(max_num_hands=maxHands,
                                    min_detection_confidence=detection_conf,
                                    min_tracking_confidence=track_conf)

    def findHands(self, image):
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)
        return self.results

    def getLandmarks(self, image):
        lmList = []
        if not hasattr(self, 'results') or not self.results.multi_hand_landmarks:
            return lmList
        hand = self.results.multi_hand_landmarks[0]
        h, w, _ = image.shape
        for id, lm in enumerate(hand.landmark):
            lmList.append((id, int(lm.x * w), int(lm.y * h)))
        return lmList

# Flask streaming setup
app = Flask(__name__)
shared_frame = {'img': None, 'lock': threading.Lock()}

def mjpeg_generator():
    while True:
        with shared_frame['lock']:
            if shared_frame['img'] is None:
                time.sleep(0.03)
                continue
            ret, jpg = cv2.imencode('.jpg', shared_frame['img'])
            if not ret:
                continue
            frame = jpg.tobytes()
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/stream')
def stream():
    return Response(mjpeg_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Camera Thread with color palette and smoothing
class CameraThread(QtCore.QThread):
    frame_ready = QtCore.pyqtSignal(np.ndarray)

    def __init__(self):
        super().__init__()
        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.tracker = HandTracker()
        self.running = True

        self.mode = 'DRAW'  # DRAW or ERASE
        self.pen_color = (0, 0, 255)
        self.pen_thickness = 6
        self.erase_radius = 30

        self.strokes = []
        self.current_stroke = None
        self.prev_point = None

        # smoothing and sensitivity control
        self.last_point = None
        self.smoothing_factor = 0.3

        # color palette setup
        self.palette_colors = [
            ((0, 0, 255), 'Red'),
            ((0, 255, 0), 'Green'),
            ((255, 0, 0), 'Blue'),
            ((0, 255, 255), 'Yellow'),
            ((255, 255, 255), 'White')
        ]
        self.hover_timer = 0
        self.hover_color_index = -1

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame = cv2.flip(frame, 1)
            self.tracker.findHands(frame)
            lmList = self.tracker.getLandmarks(frame)

            draw_mode = False
            erase_mode = False

            if lmList:
                d = {id: (x, y) for id, x, y in lmList}
                if 8 in d and 6 in d and 12 in d and 10 in d:
                    ix, iy = d[8]
                    mx, my = d[12]

                    # Apply exponential smoothing
                    if self.last_point is not None:
                        ix = int(self.smoothing_factor * ix + (1 - self.smoothing_factor) * self.last_point[0])
                        iy = int(self.smoothing_factor * iy + (1 - self.smoothing_factor) * self.last_point[1])
                    self.last_point = (ix, iy)

                    # Gesture detection
                    if iy < d[6][1] and my > d[10][1]:
                        draw_mode = True
                    elif iy < d[6][1] and my < d[10][1]:
                        erase_mode = True

                    # Check hover on color palette
                    self.check_color_hover(ix, iy)

                    if self.mode == 'DRAW' and draw_mode:
                        if self.current_stroke is None:
                            self.current_stroke = {'color': self.pen_color, 'thickness': self.pen_thickness, 'points': []}
                        self.current_stroke['points'].append((ix, iy))
                    elif self.mode == 'ERASE' or erase_mode:
                        for s in self.strokes:
                            s['points'] = [p for p in s['points'] if np.linalg.norm(np.array(p) - np.array((ix, iy))) > self.erase_radius]

                    if not draw_mode and self.current_stroke:
                        self.strokes.append(self.current_stroke)
                        self.current_stroke = None

            overlay = np.zeros_like(frame)
            for s in self.strokes:
                for i in range(1, len(s['points'])):
                    cv2.line(overlay, s['points'][i-1], s['points'][i], s['color'], s['thickness'])

            if self.current_stroke:
                for i in range(1, len(self.current_stroke['points'])):
                    cv2.line(overlay, self.current_stroke['points'][i-1], self.current_stroke['points'][i], self.current_stroke['color'], self.current_stroke['thickness'])

            frame = cv2.addWeighted(frame, 0.5, overlay, 1, 0)

            # Draw color palette bar
            frame = self.draw_palette(frame)

            # Display color/mode indicators
            cv2.rectangle(frame, (10, 50), (100, 100), self.pen_color if self.mode == 'DRAW' else (255, 255, 255), -1)
            text_color = (255, 255, 255) if self.mode == 'DRAW' else (0, 0, 0)
            cv2.putText(frame, self.mode, (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)

            self.frame_ready.emit(frame)
            with shared_frame['lock']:
                shared_frame['img'] = frame.copy()

            time.sleep(0.02)

    def check_color_hover(self, x, y):
        bar_y1, bar_y2 = FRAME_HEIGHT - 80, FRAME_HEIGHT - 20
        box_width = FRAME_WIDTH // len(self.palette_colors)

        if bar_y1 <= y <= bar_y2:
            index = x // box_width
            if 0 <= index < len(self.palette_colors):
                if self.hover_color_index == index:
                    self.hover_timer += 1
                else:
                    self.hover_color_index = index
                    self.hover_timer = 0

                if self.hover_timer > 10:
                    self.pen_color = self.palette_colors[index][0]
                    self.hover_timer = 0
            else:
                self.hover_color_index = -1
                self.hover_timer = 0
        else:
            self.hover_color_index = -1
            self.hover_timer = 0

    def draw_palette(self, frame):
        box_width = FRAME_WIDTH // len(self.palette_colors)
        y1, y2 = FRAME_HEIGHT - 80, FRAME_HEIGHT - 20
        for i, (color, name) in enumerate(self.palette_colors):
            x1, x2 = i * box_width, (i + 1) * box_width
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
            if i == self.hover_color_index:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
            cv2.putText(frame, name, (x1 + 10, y2 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        return frame

    def stop(self):
        self.running = False
        self.cap.release()

class CanvasWidget(QtWidgets.QLabel):
    def update_from_frame(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QtGui.QImage(rgb.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        self.setPixmap(QtGui.QPixmap.fromImage(qimg))

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Virtual Air Notepad (Gesture Palette)')
        self.setGeometry(100, 100, 1000, 700)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        self.setCentralWidget(central)

        self.canvas_widget = CanvasWidget()
        layout.addWidget(self.canvas_widget)

        btn_layout = QtWidgets.QHBoxLayout()
        self.btn_draw = QtWidgets.QPushButton('Draw Mode (D)')
        self.btn_draw.clicked.connect(lambda: self.set_mode('DRAW'))
        self.btn_erase = QtWidgets.QPushButton('Erase Mode (E)')
        self.btn_erase.clicked.connect(lambda: self.set_mode('ERASE'))
        self.btn_clear = QtWidgets.QPushButton('Clear (C)')
        self.btn_clear.clicked.connect(self.clear_canvas)

        btn_layout.addWidget(self.btn_draw)
        btn_layout.addWidget(self.btn_erase)
        btn_layout.addWidget(self.btn_clear)
        layout.addLayout(btn_layout)

        self.cam_thread = CameraThread()
        self.cam_thread.frame_ready.connect(self.on_frame)
        self.cam_thread.start()

    def set_mode(self, mode):
        self.cam_thread.mode = mode

    def clear_canvas(self):
        self.cam_thread.strokes = []

    @QtCore.pyqtSlot(np.ndarray)
    def on_frame(self, frame):
        self.canvas_widget.update_from_frame(frame)

    def keyPressEvent(self, event):
        key = event.key()
        if key == QtCore.Qt.Key_D:
            self.set_mode('DRAW')
        elif key == QtCore.Qt.Key_E:
            self.set_mode('ERASE')
        elif key == QtCore.Qt.Key_C:
            self.clear_canvas()
        elif key == QtCore.Qt.Key_R:
            self.cam_thread.pen_color = (0, 0, 255)
        elif key == QtCore.Qt.Key_G:
            self.cam_thread.pen_color = (0, 255, 0)
        elif key == QtCore.Qt.Key_B:
            self.cam_thread.pen_color = (255, 0, 0)
        elif key == QtCore.Qt.Key_Y:
            self.cam_thread.pen_color = (0, 255, 255)
        elif key == QtCore.Qt.Key_W:
            self.cam_thread.pen_color = (255, 255, 255)

    def closeEvent(self, event):
        self.cam_thread.stop()
        event.accept()

def start_flask():
    app.run(host='0.0.0.0', port=FLASK_PORT, threaded=True)

def main():
    if STREAM_ENABLED:
        threading.Thread(target=start_flask, daemon=True).start()

    app_qt = QtWidgets.QApplication(sys.argv)
    wnd = MainWindow()
    wnd.show()
    sys.exit(app_qt.exec_())

if __name__ == '__main__':
    main()