# AI_ADAS_single_file.py
# Final cleaned ADAS (Option A) - Accurate road-only detections, pothole filtering,
# lane detection, collision & lane-deviation warnings, night vision, smooth HUD.
#
# Usage:
#   python AI_ADAS_single_file.py --video road_video.mp4
# Optional:
#   --skip N       process every N-th frame (helps on slower machines)
#   --conf 0.35    detection confidence threshold
#   --minpothole   minimum pothole area (defaults tuned)
#   --onnx PATH    path to ONNX model (yolov5n.onnx)

import os
import cv2
import math
import argparse
import urllib.request
import numpy as np
from collections import deque

# ---------------------- Default Parameters ----------------------
DEFAULT_ONNX = "yolov5n.onnx"
CONF_THRES = 0.35
INPUT_SIZE = 640
NMS_THRESHOLD = 0.45
COLLISION_DISTANCE_M = 7.0

SMOOTH_FRAMES = 6
LANE_SMOOTH_ALPHA = 0.85

MIN_POTHOLE_AREA = 700     # tune: larger -> fewer potholes
MAX_POTHOLE_AREA = 6000
MOTION_MIN_AREA = 500

WINDOW_FRAMES = 3
PERSIST_FRAMES = 2
# ---------------------------------------------------------------

# small helper to play alert on windows if available
def safe_play_alert(path="alert.mp3"):
    try:
        import winsound
        if os.path.exists(path):
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
    except Exception:
        pass

class MovingAverage:
    def __init__(self, window=SMOOTH_FRAMES):
        self.window = window
        self.q = deque(maxlen=window)
    def push(self, v): self.q.append(v)
    def avg(self): return (sum(self.q)/len(self.q)) if self.q else 0.0

# ---------------------- Lane detection ----------------------
class LaneDetector:
    def __init__(self):
        self.last_left = None
        self.last_right = None
    def detect(self, frame):
        h,w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray,(7,7),0)
        edges = cv2.Canny(blur,80,160)
        mask = np.zeros_like(edges)
        poly = np.array([[
            (int(0.05*w), h),
            (int(0.05*w), int(0.6*h)),
            (int(0.95*w), int(0.6*h)),
            (int(0.95*w), h)
        ]], np.int32)
        cv2.fillPoly(mask, poly, 255)
        cropped = cv2.bitwise_and(edges, mask)
        lines = cv2.HoughLinesP(cropped,1,np.pi/180,60,minLineLength=60,maxLineGap=40)
        left_lines, right_lines = [], []
        if lines is not None:
            for x1,y1,x2,y2 in lines[:,0]:
                if abs(y2-y1) < 20: continue
                slope = (y2-y1)/(x2-x1+1e-6)
                if slope < -0.3: left_lines.append((x1,y1,x2,y2))
                elif slope > 0.3: right_lines.append((x1,y1,x2,y2))
        left = self._fit(left_lines, h)
        right = self._fit(right_lines, h)
        self.last_left = self._exp_smooth(self.last_left, left)
        self.last_right = self._exp_smooth(self.last_right, right)
        lanes=[]
        if self.last_left: lanes.append(self.last_left)
        if self.last_right: lanes.append(self.last_right)
        return lanes
    def _fit(self, lines, h):
        if not lines: return None
        xs, ys = [], []
        for x1,y1,x2,y2 in lines:
            xs += [x1,x2]; ys += [y1,y2]
        a,b = np.polyfit(ys, xs, 1)
        yb = h; yt = int(0.6*h)
        return (int(a*yb + b), yb, int(a*yt + b), yt)
    def _exp_smooth(self, old, new):
        if new is None: return old
        if old is None: return new
        return (
            int(LANE_SMOOTH_ALPHA*old[0] + (1-LANE_SMOOTH_ALPHA)*new[0]),
            int(LANE_SMOOTH_ALPHA*old[1] + (1-LANE_SMOOTH_ALPHA)*new[1]),
            int(LANE_SMOOTH_ALPHA*old[2] + (1-LANE_SMOOTH_ALPHA)*new[2]),
            int(LANE_SMOOTH_ALPHA*old[3] + (1-LANE_SMOOTH_ALPHA)*new[3]),
        )
    def draw(self, frame, lanes):
        out = frame.copy()
        for (x1,y1,x2,y2) in lanes:
            cv2.line(out,(x1,y1),(x2,y2),(0,255,0),6)
        return out
    def center_offset(self, frame, lanes):
        h,w = frame.shape[:2]
        if not lanes: return 0.0
        bottoms=[]
        for (x1,y1,x2,y2) in lanes:
            bottoms.append(x1 if y1>y2 else x2)
        avg = sum(bottoms)/len(bottoms)
        return (avg - w/2)/(w/2)

# ---------------------- Pothole detector (fixed) ----------------------
class PotholeDetector:
    def __init__(self, min_area=MIN_POTHOLE_AREA, max_area=MAX_POTHOLE_AREA):
        self.history = deque(maxlen=WINDOW_FRAMES)
        self.min_area = min_area
        self.max_area = max_area

    def detect(self, frame, lanes=None):
        h,w = frame.shape[:2]
        if lanes and len(lanes)==2:
            left = lanes[0]; right = lanes[1]
            x_left = min(left[0], left[2]); x_right = max(right[0], right[2])
            roi_x1 = max(0, x_left + 20); roi_x2 = min(w, x_right - 20)
            roi = frame[int(0.55*h):h, roi_x1:roi_x2] if roi_x2>roi_x1 else frame[int(0.55*h):h,:]
            x_off = roi_x1
        else:
            roi = frame[int(0.55*h):h, int(0.15*w):int(0.85*w)]
            x_off = int(0.15*w)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray,(7,7),0)
        _, th = cv2.threshold(blur,70,255,cv2.THRESH_BINARY_INV)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        holes = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area or area > self.max_area: continue
            x,y,wbox,hbox = cv2.boundingRect(c)
            patch = gray[max(0,y-3):min(y+hbox+3, gray.shape[0]), max(0,x-3):min(x+wbox+3, gray.shape[1])]
            if patch.size == 0: continue
            # require patch to be noticeably darker than ROI mean (reduces grass)
            if np.mean(patch) > (np.mean(gray) - 8):
                continue
            holes.append((x + x_off, y + int(0.55*h), wbox, hbox))

        # merge overlapping holes (largest first)
        merged = []
        holes_sorted = sorted(holes, key=lambda z: z[2]*z[3], reverse=True)
        for (x,y,wbox,hbox) in holes_sorted:
            overlap=False
            for (mx,my,mw,mh) in merged:
                if (x < mx+mw and x+wbox > mx and y < my+mh and y+hbox > my):
                    overlap=True; break
            if not overlap:
                merged.append((x,y,wbox,hbox))

        centers = [(int(x+wbox/2), int(y+hbox/2)) for (x,y,wbox,hbox) in merged]
        self.history.append(centers)

        persisted=[]
        for (x,y,wbox,hbox) in merged:
            cx = int(x + wbox/2); cy = int(y + hbox/2)
            count = 0
            for frame_centers in self.history:
                for (px,py) in frame_centers:
                    if math.hypot(cx-px, cy-py) < 30:
                        count += 1; break
            if count >= PERSIST_FRAMES:
                persisted.append((x,y,wbox,hbox))
        return persisted

    def draw(self, frame, holes):
        out = frame.copy()
        for x,y,wbox,hbox in holes:
            cv2.rectangle(out,(x,y),(x+wbox,y+hbox),(0,165,255),2)
            cv2.putText(out,"POTHOLE",(x,y-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,165,255),2)
        return out

# ---------------------- YOLO ONNX detector (with geometry + persistence) ----------------------
class YOLODetector:
    def __init__(self, model=DEFAULT_ONNX, conf_thres=CONF_THRES, input_size=INPUT_SIZE):
        self.model = model
        self.conf_thres = conf_thres
        self.input_size = input_size
        self.net = None
        self.names = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
                      "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog",
                      "horse","sheep","cow","elephant","bear","zebra","giraffe"]
        self._load()
        self.history = deque(maxlen=WINDOW_FRAMES)

    def _load(self):
        if not os.path.exists(self.model):
            print("ONNX model not found:", self.model)
            self.net = None
            return
        try:
            self.net = cv2.dnn.readNetFromONNX(self.model)
            print("Loaded ONNX model:", self.model)
        except Exception as e:
            print("Failed to load ONNX:", e)
            self.net = None

    def _passes_geo(self, box, frame):
        x,y,w,h,label,conf = box
        H,W = frame.shape[:2]
        # bottom must be below horizon
        if (y+h) < int(0.28*H): return False
        # discard boxes too small
        if w*h < 500: return False
        ar = w/float(h+1e-6)
        if ar > 6 or ar < 0.2: return False
        cx = x + w/2
        if cx < 0.05*W or cx > 0.95*W: return False
        return True

    def infer(self, frame):
        if self.net is None: return []
        H,W = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame,(self.input_size,self.input_size)),
                                     1/255.0,(self.input_size,self.input_size),swapRB=True,crop=False)
        self.net.setInput(blob)
        preds = self.net.forward()
        preds = np.squeeze(preds)
        if preds.ndim == 1:
            preds = preds[np.newaxis,:]
        raw=[]
        for det in preds:
            conf_obj = float(det[4])
            if conf_obj < self.conf_thres: continue
            scores = det[5:]
            if scores.size == 0: continue
            cls = int(np.argmax(scores))
            cls_conf = float(scores[cls]) * conf_obj
            if cls_conf < self.conf_thres: continue
            cx,cy,wbox,hbox = det[:4]
            cx *= W; cy *= H; wbox *= W; hbox *= H
            x1 = int(cx - wbox/2); y1 = int(cy - hbox/2)
            label = self.names[cls] if cls < len(self.names) else f"obj{cls}"
            raw.append((x1,y1,int(wbox),int(hbox),label,float(cls_conf)))
        if not raw:
            self.history.append([]); return []
        boxes_nms = [[int(x),int(y),int(w),int(h)] for (x,y,w,h,_,_) in raw]
        scores = [s for (_,_,_,_,_,s) in raw]
        try:
            idxs = cv2.dnn.NMSBoxes(boxes_nms, scores, self.conf_thres, NMS_THRESHOLD)
        except Exception:
            idxs = []
        kept = []
        if len(idxs)>0:
            for i in idxs.flatten():
                kept.append(raw[i])
        else:
            kept = raw[:]
        filtered = []
        for (x,y,w,h,label,conf) in kept:
            if self._passes_geo((x,y,w,h,label,conf), frame):
                filtered.append((x,y,w,h,label,conf,None))
        centers = [(int(x+w/2), int(y+h/2)) for (x,y,w,h,label,conf,tid) in filtered]
        self.history.append(centers)
        persisted=[]
        for (x,y,w,h,label,conf,tid) in filtered:
            cx=int(x+w/2); cy=int(y+h/2)
            count=0
            for fcenters in self.history:
                for (px,py) in fcenters:
                    if math.hypot(px-cx, py-cy) < 40:
                        count+=1; break
            if count >= PERSIST_FRAMES:
                persisted.append((x,y,w,h,label,conf,tid))
        return persisted

    def pseudo_distance(self, box, frame):
        x,y,w,h,label,conf,tid = box
        H = frame.shape[0]
        ratio = float(h)/float(H)
        return max(0.5, 60.0*(1.0 - ratio))

    def draw(self, frame, boxes):
        out = frame.copy()
        for (x,y,w,h,label,conf,tid) in boxes:
            if label in ("car","truck","bus","motorcycle","bicycle","train"):
                color=(255,160,0)
            elif label in ("dog","cat","cow","horse","sheep","elephant"):
                color=(180,0,180)
            elif label=="person":
                color=(0,200,0)
            elif label=="traffic light":
                color=(0,200,200)
            else:
                color=(0,0,200)
            cv2.rectangle(out,(x,y),(x+w,y+h),color,2)
            cv2.putText(out, f"{label}", (x, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return out

# ---------------------- Motion fallback (persistent) ----------------------
class MotionDetector:
    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=True)
        self.history = deque(maxlen=WINDOW_FRAMES)
    def infer(self, frame):
        fg = self.bg.apply(frame)
        _, th = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        centers=[]
        H,W = frame.shape[:2]
        for c in contours:
            area = cv2.contourArea(c)
            if area < MOTION_MIN_AREA: continue
            x,y,w,h = cv2.boundingRect(c)
            label = "car" if w>40 and h>30 else "person"
            conf = min(0.9, 0.3 + (area/10000.0))
            boxes.append((x,y,w,h,label,conf,None))
            centers.append((int(x+w/2), int(y+h/2)))
        self.history.append(centers)
        persisted=[]
        for (x,y,w,h,label,conf,tid) in boxes:
            cx=int(x+w/2); cy=int(y+h/2)
            count=0
            for frame_centers in self.history:
                for (px,py) in frame_centers:
                    if math.hypot(px-cx, py-cy) < 40:
                        count += 1; break
            if count >= PERSIST_FRAMES:
                persisted.append((x,y,w,h,label,conf,tid))
        return persisted
    def draw(self, frame, boxes):
        out = frame.copy()
        for (x,y,w,h,label,conf,tid) in boxes:
            color=(255,160,0) if label=="car" else (0,200,0)
            cv2.rectangle(out,(x,y),(x+w,y+h),color,2)
            cv2.putText(out,label,(x,y-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
        return out

# ---------------------- Simple tracker internal (no ID printed) ----------------------
class SimpleTracker:
    def __init__(self, max_lost=8):
        self.next_id = 0
        self.objects = {}
        self.tracks = {}
        self.lost = {}
        self.max_lost = max_lost
        self.cross_total = 0
    def update(self, detections):
        centers=[]
        for d in detections:
            x,y,w,h,label,conf,tid = d
            centers.append((int(x+w/2), int(y+h/2), label))
        if not self.objects:
            for c in centers:
                oid=self.next_id; self.next_id+=1
                self.objects[oid]=(c[0],c[1],c[2])
                self.tracks[oid]=deque([(c[0],c[1])],maxlen=12)
                self.lost[oid]=0
            return self.objects,self.tracks
        used_new=set()
        for oid,prev in list(self.objects.items()):
            best_j=-1; best_d=1e9
            for j,(cx,cy,label) in enumerate(centers):
                if j in used_new: continue
                d=math.hypot(prev[0]-cx, prev[1]-cy)
                if d<best_d: best_d=d; best_j=j
            if best_j!=-1 and best_d<120:
                cx,cy,label=centers[best_j]
                self.objects[oid] = (cx,cy,label)
                self.tracks.setdefault(oid, deque(maxlen=12)).append((cx,cy))
                self.lost[oid]=0
                used_new.add(best_j)
            else:
                self.lost[oid]=self.lost.get(oid,0)+1
        for j,(cx,cy,label) in enumerate(centers):
            if j in used_new: continue
            oid=self.next_id; self.next_id+=1
            self.objects[oid]=(cx,cy,label)
            self.tracks[oid]=deque([(cx,cy)],maxlen=12)
            self.lost[oid]=0
        rem=[oid for oid,cnt in self.lost.items() if cnt>self.max_lost]
        for oid in rem:
            if oid in self.objects: del self.objects[oid]
            if oid in self.tracks: del self.tracks[oid]
            if oid in self.lost: del self.lost[oid]
        return self.objects,self.tracks

# ---------------------- Traffic light color helper ----------------------
def detect_traffic_light_color(frame, box):
    x,y,w,h,label,conf,tid = box
    pad = int(max(8, w*0.2))
    x1 = max(0, x-pad); y1 = max(0, y-pad); x2 = min(frame.shape[1], x+w+pad); y2 = min(frame.shape[0], y+h+pad)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0: return "UNKNOWN"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    low_red1 = np.array([0,120,120]); high_red1 = np.array([10,255,255])
    low_red2 = np.array([160,120,120]); high_red2 = np.array([179,255,255])
    low_yellow = np.array([15,120,120]); high_yellow = np.array([35,255,255])
    low_green = np.array([35,80,80]); high_green = np.array([95,255,255])
    r = np.sum(cv2.inRange(hsv, low_red1, high_red1)>0) + np.sum(cv2.inRange(hsv, low_red2, high_red2)>0)
    y = np.sum(cv2.inRange(hsv, low_yellow, high_yellow)>0)
    g = np.sum(cv2.inRange(hsv, low_green, high_green)>0)
    maxi = max(r,y,g)
    if maxi == 0: return "UNKNOWN"
    if maxi == r: return "RED"
    if maxi == y: return "YELLOW"
    return "GREEN"

# ---------------------- Main ADAS orchestrator ----------------------
class AIADAS:
    def __init__(self, video_path, onnx=DEFAULT_ONNX, conf_thres=CONF_THRES, skip=1, min_pothole=MIN_POTHOLE_AREA):
        self.video = video_path
        self.lane = LaneDetector()
        self.pothole = PotholeDetector(min_area=min_pothole)
        self.yolo = YOLODetector(model=onnx, conf_thres=conf_thres)
        self.motion = MotionDetector()
        self.tracker = SimpleTracker()
        self.sm_nearest = MovingAverage()
        self.sm_veh = MovingAverage()
        self.sm_pers = MovingAverage()
        self.sm_anim = MovingAverage()
        self.sm_pot = MovingAverage()
        self.crossings = 0
        self.night = True
        self.frame_idx = 0
        self.skip = max(1, int(skip))

    def run(self):
        if not os.path.exists(self.video):
            print("Video not found:", self.video)
            return
        cap = cv2.VideoCapture(self.video)
        print("Starting ADAS... (q quit, n toggle night, c clear counters)")

        prev_front = None
        while True:
            ret, frame = cap.read()
            if not ret: break
            self.frame_idx += 1
            H,W = frame.shape[:2]
            proc = frame.copy()
            # night vision enhancement
            if self.night:
                lab = cv2.cvtColor(proc, cv2.COLOR_BGR2LAB)
                L,a,b = cv2.split(lab)
                L = cv2.createCLAHE(clipLimit=2.0).apply(L)
                proc = cv2.cvtColor(cv2.merge((L,a,b)), cv2.COLOR_LAB2BGR)
            # lane detection
            lanes = self.lane.detect(proc)
            offset = self.lane.center_offset(proc, lanes)
            # detection: run ONNX only on appropriate frames to avoid blocking optionally
            boxes = []
            run_detector = (self.yolo.net is not None)
            if run_detector:
                if (self.frame_idx % self.skip) == 0:
                    boxes = self.yolo.infer(proc)
                    cached_boxes = boxes
                else:
                    boxes = cached_boxes if 'cached_boxes' in locals() else []
            else:
                boxes = self.motion.infer(proc)
            # categorize
            veh_boxes = [b for b in boxes if b[4] in ("car","truck","bus","motorcycle","bicycle","train")]
            pers_boxes = [b for b in boxes if b[4] == "person"]
            anim_boxes = [b for b in boxes if b[4] in ("dog","cat","cow","horse","sheep","elephant")]
            # nearest smoothing
            nearest = 999.0
            for b in boxes:
                try:
                    d = self.yolo.pseudo_distance(b, proc) if self.yolo.net is not None else max(0.5, 60.0*(1.0 - (b[3]/float(H))))
                except:
                    d = max(0.5, 60.0*(1.0 - (b[3]/float(H))))
                nearest = min(nearest, d)
            self.sm_nearest.push(nearest if nearest<999 else 999)
            # tracker update
            objs, tracks = self.tracker.update(boxes)
            # crossing detection
            center_x = W//2
            cross_now = 0
            for oid, pts in list(tracks.items()):
                if len(pts) >= 6:
                    xs = [p[0] for p in pts]
                    if min(xs) < center_x*0.9 and max(xs) > center_x*1.1:
                        cross_now += 1
                        try:
                            del tracks[oid]; del self.tracker.objects[oid]
                        except:
                            pass
            self.crossings += cross_now
            # potholes
            potholes = self.pothole.detect(proc, lanes if lanes else None)
            # front vehicle collision detection
            front_vehicle=None; front_dist=999.0
            for b in veh_boxes:
                x,y,wbox,hbox,label,conf,tid = b
                cx = x + wbox/2; cy = y + hbox/2
                if abs(cx - center_x) < W*0.25 and cy > H*0.25:
                    d = self.yolo.pseudo_distance(b, proc) if self.yolo.net is not None else max(0.5, 60.0*(1.0 - (hbox/float(H))))
                    if d < front_dist:
                        front_dist = d; front_vehicle = b
            if front_dist < 999:
                prev_front = 0.9*(prev_front if prev_front else front_dist) + 0.1*front_dist
            else:
                prev_front = None
            # smoothing counts
            self.sm_veh.push(len(veh_boxes))
            self.sm_pers.push(len(pers_boxes))
            self.sm_anim.push(len(anim_boxes))
            self.sm_pot.push(len(potholes))
            # compute risk
            risk = 0.0
            risk = max(risk, min(1.0, abs(offset)*0.9))
            nearest_s = self.sm_nearest.avg()
            if nearest_s < 999 and nearest_s < 8:
                risk = max(risk, 0.99)
            veh_count = int(round(self.sm_veh.avg()))
            pers_count = int(round(self.sm_pers.avg()))
            anim_count = int(round(self.sm_anim.avg()))
            pot_count = int(round(self.sm_pot.avg()))
            tl_color = "NONE"
            for b in boxes:
                if b[4] == "traffic light":
                    tl_color = detect_traffic_light_color(proc, b); break
            # draw outputs
            out = frame.copy()
            out = self.lane.draw(out, lanes)
            if self.yolo.net is not None:
                out = self.yolo.draw(out, boxes)
            else:
                out = self.motion.draw(out, boxes)
            out = self.pothole.draw(out, potholes)
            # HUD
            cv2.rectangle(out, (0,0),(W,48),(0,0,0),-1)
            col = (0,200,0) if risk<0.45 else (0,140,255) if risk<0.75 else (0,0,255)
            cv2.putText(out, f"RISK: {int(risk*100)}%", (8,32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
            cv2.putText(out, f"Lane offset: {offset:+.2f}", (240,32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            ntext = f"Nearest: {nearest_s:.1f}m" if nearest_s < 999 else "Nearest: --"
            cv2.putText(out, ntext, (460,32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
            cv2.putText(out, f"TL: {tl_color}", (650,32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,180,0), 1)
            cv2.putText(out, f"Veh:{veh_count} Pers:{pers_count} Anim:{anim_count} Pot:{pot_count}", (780,32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
            if abs(offset) > 0.4:
                side = "LEFT" if offset < 0 else "RIGHT"
                cv2.putText(out, f"LANE DEVIATION: {side}", (8,72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            if self.crossings > 0:
                cv2.putText(out, f"Crossings: {self.crossings}", (8,108), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,140,255), 2)
            if pot_count > 0:
                cv2.putText(out, f"POTHOLES:{pot_count}", (W-260,72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,165,255), 2)
            if front_vehicle is not None and (prev_front is not None and prev_front < COLLISION_DISTANCE_M):
                cv2.putText(out, "COLLISION WARNING!", (8,140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 3)
            cv2.imshow("AI ADAS", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            if key == ord('n'): self.night = not self.night
            if key == ord('c'): self.crossings = 0
        cap.release(); cv2.destroyAllWindows()

# ---------------------- CLI ----------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=str, default="road_video.mp4")
    p.add_argument("--skip", type=int, default=1, help="process every Nth frame (1 = every frame)")
    p.add_argument("--conf", type=float, default=CONF_THRES, help="confidence threshold")
    p.add_argument("--onnx", type=str, default=DEFAULT_ONNX, help="path to yolov5n.onnx")
    p.add_argument("--minpothole", type=int, default=MIN_POTHOLE_AREA, help="min pothole area")
    args = p.parse_args()

    app = AIADAS(args.video, onnx=args.onnx, conf_thres=args.conf, skip=args.skip, min_pothole=args.minpothole)
    app.run()
