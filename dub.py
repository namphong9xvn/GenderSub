import os, sys, re, csv, wave, queue, threading, subprocess, tempfile, traceback
if sys.stdout is None: sys.stdout = open(os.devnull, "w")
if sys.stderr is None: sys.stderr = open(os.devnull, "w")
import numpy as np, imageio_ffmpeg

SR, MAX_SPEED = 48000, 1.3
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BASE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")

def ffmpeg(*args):
    p = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", *args], capture_output=True, creationflags=NOWIN)
    if p.returncode: raise RuntimeError(p.stderr.decode("utf-8", "ignore")[-500:])
    return p.stdout

def decode(path, speed=1.0):
    raw = ffmpeg("-i", path, "-af", f"atempo={speed:.3f}", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-")
    x = np.frombuffer(raw, np.float32)
    loud = np.flatnonzero(np.abs(x) > 0.01)
    return x[loud[0]:loud[-1]+1] if len(loud) else x[:0]

def speak(tts, text, voice, path):
    tts.save(tts.infer(text, voice=voice), path)

def read_srt(path, lab):
    cues = []
    for block in re.split(r"\n\s*\n", open(path, encoding="utf-8-sig").read().replace("\r", "")):
        m = TIME.search(block)
        if not m: continue
        g = [int(x) for x in m.groups()]
        body = re.sub(r"<[^>]+>", "", block[m.end():]).strip()
        tag = re.match(r"([AB]):\s*", body)
        if tag:
            if tag[1] != lab: raise ValueError(f"Chọn nhầm ô: {os.path.basename(path)} có câu nhãn {tag[1]}.")
            body = body[tag.end():]
        sec = lambda a: a[0]*3600 + a[1]*60 + a[2] + a[3]/1000
        cues.append((sec(g[:4]), sec(g[4:]), lab, " ".join(body.split())))
    return cues

def dub(tts, files, voices, log, progress):
    # files: {"A": sub nam, "B": sub nu}. Xep chung mot dong thoi gian de hai giong khong de len nhau
    cues = sorted(c for lab, p in files.items() if p for c in read_srt(p, lab))
    if not cues: raise ValueError("Không có câu thoại nào.")
    tmp = tempfile.mkdtemp()
    size = int((max(c[1] for c in cues) + 30) * SR)
    tracks = {lab: np.zeros(size, np.float32) for lab in {c[2] for c in cues}}
    report, free, last = [], 0.0, 0
    for i, (start, end, lab, text) in enumerate(cues):
        nxt = cues[i+1][0] if i+1 < len(cues) else end + 3
        if re.search(r"\w", text):
            raw = os.path.join(tmp, "line.wav")
            speak(tts, text, voices[lab], raw)
            x = decode(raw)
            at = max(start, free)
            speed = min(MAX_SPEED, max(1.0, len(x)/SR/max(0.3, nxt - at - 0.05)))
            if speed > 1.01: x = decode(raw, speed)
            a = int(at*SR); x = x[:max(0, size-a)]
            tracks[lab][a:a+len(x)] += x
            free = at + len(x)/SR
            last = max(last, a+len(x), int(end*SR))
            if free - nxt > 0.1: report.append([start, lab, f"{free-nxt:.1f}", text])
        progress((i+1)*100/len(cues))
    first = files.get("A") or files.get("B")
    stem = re.sub(r"_(nam|nu)$", "", os.path.splitext(first)[0])
    for lab, track in tracks.items():
        out = f"{stem}_giong_{'nam' if lab == 'A' else 'nu'}.wav"
        with wave.open(out, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
            w.writeframes((np.clip(track[:last], -1, 1)*32767).astype(np.int16).tobytes())
        log(f"Đã xuất: {out}")
    if report:
        with open(stem + "_cau_dai.csv", "w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([["Giây", "Nhãn", "Tràn (giây)", "Nội dung"], *report])
        log(f"{len(report)} câu còn tràn, nên rút gọn lời (xem _cau_dai.csv).")

def main():
    import tkinter as tk
    from tkinter import filedialog
    import customtkinter as ctk, ui
    from vieneu import Vieneu
    ctk.set_appearance_mode("system")
    root = ctk.CTk(fg_color=ui.BG); ui.init_fonts(root)
    root.title("Lồng tiếng Nam / Nữ"); root.geometry("640x520"); root.columnconfigure(0, weight=1); root.rowconfigure(4, weight=1)
    q, state, paths, menus = queue.Queue(), {}, {}, {}

    def run(job):
        if state.get("busy"): return
        state["busy"] = True
        def work():
            try: job()
            except Exception as e: q.put(("log", f"LỖI: {e}"))
            state["busy"] = False
        threading.Thread(target=work, daemon=True).start()

    def preview(lab):
        if "tts" not in state: return
        voice = state["voices"][menus[lab].get()]
        def job():
            import winsound
            path = os.path.join(tempfile.gettempdir(), "gs_thu.wav")
            speak(state["tts"], "Xin chào, đây là giọng đọc thử.", voice, path)
            winsound.PlaySound(path, winsound.SND_FILENAME)
        run(job)

    for r, (lab, name) in enumerate((("A", "Sub giọng NAM"), ("B", "Sub giọng NỮ"))):
        box_ = ui.card(root); box_.grid(row=r, column=0, sticky="ew", padx=16, pady=(14, 0)); box_.columnconfigure(0, weight=1)
        ctk.CTkLabel(box_, text=name, font=ui.font(15, "bold")).grid(row=0, column=0, sticky="w", padx=14, pady=(8, 2))
        paths[lab] = tk.StringVar()
        ctk.CTkEntry(box_, textvariable=paths[lab], font=ui.font()).grid(row=1, column=0, sticky="ew", padx=14)
        ui.button(box_, "Chọn…", lambda v=paths[lab]: v.set(filedialog.askopenfilename(filetypes=[("SRT", "*.srt")]) or v.get()), width=90).grid(row=1, column=1, padx=(0, 14))
        menus[lab] = ctk.CTkOptionMenu(box_, values=["Đang tải giọng…"], font=ui.font())
        menus[lab].grid(row=2, column=0, sticky="ew", padx=14, pady=10)
        ui.button(box_, "Nghe thử", lambda l=lab: preview(l), width=90).grid(row=2, column=1, padx=(0, 14))

    def start():
        files = {lab: v.get() for lab, v in paths.items() if v.get()}
        if "tts" not in state or not files or not all(map(os.path.isfile, files.values())):
            return q.put(("log", "Hãy đợi nạp giọng xong và chọn ít nhất một file sub."))
        voices = {lab: state["voices"][m.get()] for lab, m in menus.items()}
        run(lambda: dub(state["tts"], files, voices, lambda m: q.put(("log", m)), lambda x: q.put(("bar", x))))

    ui.button(root, "Tạo giọng và xuất âm thanh", start, primary=True, height=42).grid(row=2, column=0, pady=14)
    bar = ctk.CTkProgressBar(root, progress_color=ui.BLUE); bar.set(0); bar.grid(row=3, column=0, sticky="ew", padx=16)
    log = ctk.CTkTextbox(root, font=ui.font()); log.grid(row=4, column=0, sticky="nsew", padx=16, pady=12)

    def load():
        q.put(("log", "Đang nạp VieNeu (lần đầu cần Internet để tải mô hình)..."))
        state["tts"] = Vieneu()
        state["voices"] = dict(state["tts"].list_preset_voices())
        q.put(("voices", list(state["voices"])))

    def poll():
        while not q.empty():
            kind, v = q.get()
            if kind == "log": log.insert("end", v + "\n"); log.see("end")
            elif kind == "bar": bar.set(v/100)
            else:
                for i, m in enumerate(menus.values()): m.configure(values=v); m.set(v[min(i, len(v)-1)])
                log.insert("end", "Đã nạp giọng. Hãy chọn giọng nam, giọng nữ và nghe thử.\n")
        root.after(100, poll)

    run(load); poll(); root.mainloop()

if __name__ == "__main__":
    if "--selftest" in sys.argv:
        try:
            import customtkinter, ui
            from vieneu import Vieneu
            t = Vieneu()
            p = os.path.join(tempfile.gettempdir(), "self.wav")
            speak(t, "Xin chào.", t.list_preset_voices()[0][1], p)
            assert len(decode(p))
        except Exception:
            open(os.path.join(BASE, "selftest.log"), "w", encoding="utf-8").write(traceback.format_exc())
            sys.exit(1)
    else:
        main()
