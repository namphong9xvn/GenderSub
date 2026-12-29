import os, sys, re, csv, wave, queue, threading, subprocess, tempfile, traceback
if sys.stdout is None: sys.stdout = open(os.devnull, "w")
if sys.stderr is None: sys.stderr = open(os.devnull, "w")
import numpy as np, imageio_ffmpeg

SR, MAX_SPEED = 48000, 1.3
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BASE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))
TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)")

def read_labeled(path):
    text = open(path, encoding="utf-8-sig").read().replace("\r", "")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        m = TIME.search(block)
        if not m: continue
        g = [int(x) for x in m.groups()]
        body = re.sub(r"<[^>]+>", "", block[m.end():]).strip()
        lab = re.match(r"([AB]):\s*", body)
        if not lab: raise ValueError("Hãy chọn file *_AB.srt (mỗi câu bắt đầu bằng A: hoặc B:).")
        sec = lambda a: a[0]*3600 + a[1]*60 + a[2] + a[3]/1000
        cues.append((sec(g[:4]), sec(g[4:]), lab[1], " ".join(body[lab.end():].split())))
    return cues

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

def dub(tts, video, bg, srt, voices, log, progress):
    cues = read_labeled(srt)
    tmp = tempfile.mkdtemp()
    track = np.zeros(int((max(c[1] for c in cues) + 15) * SR), np.float32)
    report, over, free = [], 0, 0.0
    for i, (start, end, lab, text) in enumerate(cues):
        nxt = cues[i+1][0] if i+1 < len(cues) else end + 3
        if re.search(r"\w", text):
            raw = os.path.join(tmp, "line.wav")
            speak(tts, text, voices[lab], raw)
            x = decode(raw)
            at = max(start, free)  # khong de de len cau truoc
            slot = max(0.3, nxt - at - 0.05)
            speed = min(MAX_SPEED, max(1.0, len(x)/SR/slot))
            if speed > 1.01: x = decode(raw, speed)
            a = int(at*SR); x = x[:len(track)-a]
            track[a:a+len(x)] += x
            free = at + len(x)/SR
            late = max(0, free - nxt)
            if late > 0.1:
                over += 1
                report.append([i+1, lab, f"{late:.1f}", text])
        progress((i+1)*95/len(cues))
    voice_wav = os.path.join(tmp, "voice.wav")
    with wave.open(voice_wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(track, -1, 1)*32767).astype(np.int16).tobytes())
    stem, ext = os.path.splitext(video)
    out = stem + "_longtieng" + (ext if ext.lower() in (".mp4", ".mkv", ".mov") else ".mkv")
    log("Đang ghép video...")
    ffmpeg("-i", video, "-i", bg, "-i", voice_wav, "-filter_complex",
           "[1:a][2:a]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]",
           "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out)
    with open(stem + "_cau_dai.csv", "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["STT", "Nhãn", "Tràn (giây)", "Nội dung"], *report])
    progress(100)
    log(f"Xong: {out}\n{over} câu còn tràn, nên rút gọn lời (xem _cau_dai.csv).")

def main():
    import tkinter as tk
    from tkinter import filedialog
    import customtkinter as ctk, ui
    from vieneu import Vieneu
    ctk.set_appearance_mode("system")
    root = ctk.CTk(fg_color=ui.BG); ui.init_fonts(root)
    root.title("GenderSub - Lồng tiếng"); root.geometry("760x520"); root.columnconfigure(1, weight=1); root.rowconfigure(7, weight=1)
    q, state = queue.Queue(), {}
    paths = [tk.StringVar() for _ in range(3)]
    for r, name in enumerate(("Video gốc", "Nhạc nền (không lời)", "Phụ đề *_AB.srt")):
        ctk.CTkLabel(root, text=name, font=ui.font()).grid(row=r, column=0, sticky="w", padx=16, pady=6)
        ctk.CTkEntry(root, textvariable=paths[r], font=ui.font()).grid(row=r, column=1, sticky="ew")
        ui.button(root, "Chọn…", lambda v=paths[r]: v.set(filedialog.askopenfilename() or v.get()), width=80).grid(row=r, column=2, padx=12)
    menus = {}
    for r, (lab, name) in enumerate((("A", "Giọng nam (A)"), ("B", "Giọng nữ (B)")), 3):
        ctk.CTkLabel(root, text=name, font=ui.font()).grid(row=r, column=0, sticky="w", padx=16, pady=6)
        menus[lab] = ctk.CTkOptionMenu(root, values=["Đang tải giọng…"], font=ui.font())
        menus[lab].grid(row=r, column=1, sticky="ew")
        ui.button(root, "Nghe thử", lambda l=lab: run(lambda: preview(l)), width=80).grid(row=r, column=2)

    def voice(lab): return state["voices"][menus[lab].get()]

    def preview(lab):
        import winsound
        path = os.path.join(tempfile.gettempdir(), "gs_thu.wav")
        speak(state["tts"], "Xin chào, đây là giọng đọc thử của tôi.", voice(lab), path)
        winsound.PlaySound(path, winsound.SND_FILENAME)

    def run(job):
        if state.get("busy"): return
        state["busy"] = True
        def work():
            try: job()
            except Exception as e: q.put(("log", f"LỖI: {e}"))
            state["busy"] = False
        threading.Thread(target=work, daemon=True).start()

    def load():
        q.put(("log", "Đang nạp VieNeu (lần đầu cần Internet để tải mô hình)..."))
        state["tts"] = Vieneu()
        state["voices"] = dict(state["tts"].list_preset_voices())
        q.put(("voices", list(state["voices"])))

    def start():
        args = [p.get() for p in paths]
        if "tts" not in state or not all(os.path.isfile(a) for a in args):
            return q.put(("log", "Hãy đợi nạp giọng xong và chọn đủ 3 tệp."))
        v = {l: voice(l) for l in "AB"}
        run(lambda: dub(state["tts"], *args, v, lambda m: q.put(("log", m)), lambda x: q.put(("bar", x))))

    ui.button(root, "Lồng tiếng và xuất video", start, primary=True, height=40).grid(row=5, column=0, columnspan=3, pady=10)
    bar = ctk.CTkProgressBar(root, progress_color=ui.BLUE); bar.set(0); bar.grid(row=6, column=0, columnspan=3, sticky="ew", padx=16)
    box = ctk.CTkTextbox(root, font=ui.font()); box.grid(row=7, column=0, columnspan=3, sticky="nsew", padx=16, pady=12)

    def poll():
        while not q.empty():
            kind, v = q.get()
            if kind == "log": box.insert("end", v + "\n"); box.see("end")
            elif kind == "bar": bar.set(v/100)
            else:
                for i, m in enumerate(menus.values()): m.configure(values=v); m.set(v[min(i, len(v)-1)])
                box.insert("end", "Đã nạp giọng. Hãy chọn và nghe thử giọng nam, giọng nữ.\n")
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
