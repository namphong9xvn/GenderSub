import os, json, urllib.request

PROMPT = ('将中文字幕翻译成越南语用于配音。输入是JSON：键是序号，"zh"是原文，"max"是越南语最多音节数。'
          "口语化、简短，人称和人名前后一致。只输出JSON：键不变，值是越南语译文字符串。")

def ask(model, items):
    body = {"model": model, "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "system", "content": PROMPT},
                         {"role": "user", "content": json.dumps(items, ensure_ascii=False)}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        try: return json.loads(json.load(r)["message"]["content"])
        except ValueError: return {}

def translate_srt(path, cues, model, progress):
    done = {}
    for s in range(0, len(cues), 20):
        for _ in range(2):  # thu lai cau bi thieu
            items = {str(i): {"zh": " ".join(cues[i]["lines"]), "max": max(3, int((cues[i]["end"]-cues[i]["start"])*4))}
                     for i in range(s, min(s+20, len(cues))) if i not in done}
            if not items: break
            got = ask(model, items)
            done.update({int(k): got[k].strip() for k in items if isinstance(got.get(k), str) and got[k].strip()})
        progress(min(100, (s+20)*100/len(cues)))
    out = os.path.splitext(path)[0] + "_vi.srt"
    with open(out, "w", encoding="utf-8-sig") as f:
        f.write("\n\n".join(f"{i+1}\n{c['time']}\n{done.get(i, ' '.join(c['lines']))}" for i, c in enumerate(cues)) + "\n")
    return out, len(cues) - len(done)
