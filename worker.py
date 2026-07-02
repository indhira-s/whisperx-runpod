#!/usr/bin/env python3
"""
Pod-side worker. Processes a shard of videos on the GPU and writes results
incrementally to <out>/results.json (a list matching transcripts_to_ingest schema).

Shard item: {profileid, queue_id, videourl, profile_name}
Result item: {profileid, queue_id, videourl, transcript_text, transcript_raw,
              source_file, coach, profile_speaker, confidence, status,
              audio_sec, proc_sec}

Speaker naming is automatic:
  - the diarizer yields SPEAKER_00/01
  - the interviewer (coach) is the speaker who says the participant's first name
    the most ("Kush, right?", "So Kush...") -> the OTHER speaker is the participant
  - coach display name is read from the Zoom video tile via OCR (best-effort),
    falling back to "Coach"
"""
import argparse, json, os, re, subprocess, sys, time, urllib.parse
from pathlib import Path

# ---------- formatting (identical to local transcribe.py) ----------

def fmt_ts(sec):
    if sec is None: sec = 0.0
    ms = int(round(sec * 1000)); h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def fill_speakers(segs):
    last = None
    for s in segs:
        if s.get("speaker"): last = s["speaker"]
        else: s["speaker"] = last
    first = next((s["speaker"] for s in segs if s.get("speaker")), "SPEAKER_00")
    for s in segs:
        if not s.get("speaker"): s["speaker"] = first
    return segs

def build_vtt(segs, name_of):
    out = ["WEBVTT", ""]; n = 0
    for s in segs:
        t = " ".join(str(s.get("text", "")).split())
        if not t: continue
        n += 1
        out += [str(n), f"{fmt_ts(s.get('start'))} --> {fmt_ts(s.get('end'))}",
                f"{name_of(s.get('speaker'))}: {t}", ""]
    return "\n".join(out)

def build_prose(segs, name_of):
    turns = []
    for s in segs:
        t = " ".join(str(s.get("text", "")).split())
        if not t: continue
        sp = s.get("speaker")
        if turns and turns[-1][0] == sp: turns[-1][1].append(t)
        else: turns.append((sp, [t]))
    return "\n".join(f"{name_of(sp)}: {' '.join(txt)}" for sp, txt in turns) + "\n"

# ---------- helpers ----------

def dropbox_direct(u):
    p = urllib.parse.urlsplit(u)
    if "dropbox.com" not in p.netloc: return u
    q = dict(urllib.parse.parse_qsl(p.query, keep_blank_values=True)); q["dl"] = "1"
    return urllib.parse.urlunsplit((p.scheme, p.netloc, p.path, urllib.parse.urlencode(q), ""))

def download(url, dest):
    subprocess.run(["curl", "-L", "-sS", "--fail", "-o", str(dest), dropbox_direct(url)], check=True)

def audio_duration(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out) if out else 0.0
    except Exception:
        return 0.0

def ocr_coach_name(video, profile_first, workdir):
    """Best-effort: read participant tile labels from a frame, return the non-participant name."""
    try:
        import pytesseract
        from PIL import Image
    except Exception:
        return None
    fr = workdir / "frame.jpg"
    for t in ("200", "120", "300"):
        subprocess.run(["ffmpeg", "-v", "error", "-ss", t, "-i", str(video),
                        "-frames:v", "1", "-q:v", "2", str(fr), "-y"], check=False)
        if not fr.exists():
            continue
        try:
            txt = pytesseract.image_to_string(Image.open(fr))
        except Exception:
            return None
        # candidate name lines: 1-3 words, alphabetic, not the participant
        names = []
        for line in txt.splitlines():
            line = line.strip()
            if 2 <= len(line) <= 40 and re.fullmatch(r"[A-Za-z][A-Za-z .'-]+", line):
                words = line.split()
                if 1 <= len(words) <= 3 and profile_first.lower() not in line.lower():
                    names.append(line)
        if names:
            # prefer the longest plausible full name
            return max(names, key=len).strip()
    return None

def assign_names(segs, profile_name, coach_name):
    """Map SPEAKER_xx -> real names via 'who says the participant's first name' heuristic."""
    profile_first = profile_name.split()[0] if profile_name else ""
    speakers = sorted({s["speaker"] for s in segs if s.get("speaker")})
    mentions = {sp: 0 for sp in speakers}
    if profile_first:
        pat = re.compile(r"\b" + re.escape(profile_first) + r"\b", re.I)
        for s in segs:
            if s.get("speaker") and pat.search(str(s.get("text", ""))):
                mentions[s["speaker"]] += 1
    coach_sp = None
    if speakers:
        if any(mentions.values()):
            coach_sp = max(speakers, key=lambda sp: mentions[sp])
        else:
            coach_sp = segs[0]["speaker"] if segs else speakers[0]  # first speaker = coach fallback
    mapping = {}
    for sp in speakers:
        if sp == coach_sp:
            mapping[sp] = coach_name or "Coach"
        else:
            mapping[sp] = profile_name or sp
    profile_sp = next((sp for sp in speakers if sp != coach_sp), None)
    conf = "high" if any(mentions.values()) else "low(first-speaker fallback)"
    return mapping, profile_sp, coach_sp, conf

# ---------- engine ----------

class Engine:
    def __init__(self, token, device="cuda", compute="float16", model="large-v3"):
        import whisperx
        from whisperx.diarize import DiarizationPipeline
        self.wx = whisperx
        self.device = device
        self.model = whisperx.load_model(model, device, compute_type=compute)
        self.align = {}
        self.diar = DiarizationPipeline(token=token, device=device)

    def align_for(self, lang):
        if lang not in self.align:
            self.align[lang] = self.wx.load_align_model(language_code=lang, device=self.device)
        return self.align[lang]

    def run(self, video):
        wx = self.wx
        audio = wx.load_audio(str(video))
        res = self.model.transcribe(audio, batch_size=16)
        lang = res.get("language") or "en"
        am, meta = self.align_for(lang)
        res = wx.align(res["segments"], am, meta, audio, self.device, return_char_alignments=False)
        d = self.diar(audio, min_speakers=2, max_speakers=2)
        res = wx.assign_word_speakers(d, res)
        return fill_speakers(res["segments"])


def atomic_write(path, obj):
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    args = ap.parse_args()

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    workdir = outdir / "work"; workdir.mkdir(exist_ok=True)
    results_path = outdir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {r["profileid"] for r in results}

    items = json.loads(Path(args.shard).read_text())
    eng = Engine(args.token)

    for i, it in enumerate(items, 1):
        pid = it.get("profileid")
        if pid in done:
            print(f"SKIP {pid} (already done)", flush=True); continue
        t0 = time.time()
        rec = {"profileid": pid, "queue_id": it.get("queue_id"),
               "videourl": it.get("videourl"), "status": "error"}
        try:
            vid = workdir / f"{pid}.mp4"
            download(it["videourl"], vid)
            dur = audio_duration(vid)
            segs = eng.run(vid)
            coach = ocr_coach_name(vid, (it.get("profile_name") or "").split()[0] if it.get("profile_name") else "", workdir) or "Coach"
            mapping, prof_sp, coach_sp, conf = assign_names(segs, it.get("profile_name", ""), coach)
            name_of = lambda sp: mapping.get(sp, sp or "Unknown")
            rec.update({
                "transcript_text": build_prose(segs, name_of),
                "transcript_raw": build_vtt(segs, name_of),
                "source_file": f"{it.get('profile_name', pid)}.txt/.vtt",
                "coach": coach, "profile_speaker": prof_sp, "confidence": conf,
                "status": "ok", "audio_sec": round(dur, 1),
                "proc_sec": round(time.time() - t0, 1),
            })
            try: vid.unlink()
            except Exception: pass
            print(f"OK [{i}/{len(items)}] {pid} audio={dur/60:.1f}m proc={rec['proc_sec']}s conf={conf}", flush=True)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            print(f"ERR [{i}/{len(items)}] {pid}: {rec['error']}", flush=True)
        results = [r for r in results if r["profileid"] != pid] + [rec]
        atomic_write(results_path, results)

    print("SHARD_DONE", flush=True)


if __name__ == "__main__":
    main()
