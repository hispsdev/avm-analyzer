import base64, hmac, json, os, shutil, subprocess, tempfile, threading, time

import cv2
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

SECRET = os.environ["ANALYZER_SECRET"]
KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
MAX_MB = int(os.environ.get("MAX_MB", "1500"))
MAX_SEC = int(os.environ.get("MAX_SECONDS", "900"))
N_FRAMES = 12
G = "https://generativelanguage.googleapis.com"
GH = {"x-goog-api-key": KEY}

app = FastAPI()
busy = threading.Semaphore(1)  # one job at a time on a small free machine
FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


class Req(BaseModel):
    source_url: str
    filename: str
    prefs: dict = {}


class Bad(Exception):
    """Permanent problem with this video; retrying will not help."""


class Quota(Exception):
    """Gemini rate or daily limit reached; try again later."""


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/analyze")
def analyze(req: Req, authorization: str = Header("")):
    if not hmac.compare_digest(authorization, f"Bearer {SECRET}"):
        raise HTTPException(401, "Unauthorized")
    if not busy.acquire(blocking=False):
        raise HTTPException(429, "Analyzer is busy")
    tmp = tempfile.mkdtemp()
    try:
        return run(req, tmp)
    except Bad as e:
        raise HTTPException(422, str(e))
    except Quota:
        raise HTTPException(429, "Gemini quota reached")
    except subprocess.CalledProcessError:
        raise HTTPException(422, "This video could not be decoded.")
    finally:
        busy.release()
        shutil.rmtree(tmp, ignore_errors=True)


def run(req: Req, tmp: str):
    src = os.path.join(tmp, "src")
    with requests.get(req.source_url, stream=True, timeout=60) as r:
        if r.status_code != 200:
            raise RuntimeError(f"Source fetch failed: {r.status_code}")
        size = 0
        with open(src, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                size += len(chunk)
                if size > MAX_MB << 20:
                    raise Bad(f"Video is larger than {MAX_MB} MB.")
                f.write(chunk)
    info = probe(src)
    if info["duration"] < 1:
        raise Bad("Video is too short or unreadable.")
    if info["duration"] > MAX_SEC:
        raise Bad(f"Video is longer than {MAX_SEC // 60} minutes.")
    cands = frames(src, info["duration"], tmp)
    analysis = gemini(src, info, req, tmp)
    for c in cands:  # frames near moments the AI called important get a small boost
        if any(abs(c["t"] - float(m.get("t", -99))) <= 1.5 for m in analysis.get("important_moments", [])):
            c["score"] = round(min(1.0, c["score"] + 0.08), 3)
    best = max(range(len(cands)), key=lambda i: cands[i]["score"])
    return {"probe": info, "candidates": cands, "best": best, "analysis": analysis}


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout
    j = json.loads(out)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    if not v:
        raise Bad("No video stream found.")
    rot = abs(int(next((d["rotation"] for d in v.get("side_data_list", []) if "rotation" in d), 0)))
    w, h = (v["height"], v["width"]) if rot in (90, 270) else (v["width"], v["height"])
    dur = float(j["format"].get("duration") or v.get("duration") or 0)
    return {"duration": dur, "width": w, "height": h, "has_audio": any(s["codec_type"] == "audio" for s in j["streams"])}


def grab(src, t, out):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{max(t, 0):.2f}", "-i", src, "-frames:v", "1",
         "-vf", "scale='min(720,iw)':-2", "-q:v", "3", out],
        check=False, timeout=90,
    )


def frames(src, dur, tmp):
    out = []
    for i in range(N_FRAMES):
        t = dur * (0.05 + 0.9 * i / (N_FRAMES - 1))
        a, b = os.path.join(tmp, f"f{i}.jpg"), os.path.join(tmp, f"g{i}.jpg")
        grab(src, t, a)
        ia = cv2.imread(a)
        if ia is None:
            continue
        grab(src, min(t + 0.3, dur - 0.05), b)
        with open(a, "rb") as f:
            out.append({"t": round(t, 2), "score": score(ia, cv2.imread(b)), "jpg_b64": base64.b64encode(f.read()).decode()})
    if not out:
        raise Bad("No frames could be extracted.")
    return out


def score(img, nxt):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    mean, std = float(g.mean()), float(g.std())
    if mean < 18 or mean > 242 or std < 10:
        return 0.0  # black, white or blank frame
    sharp = min(cv2.Laplacian(g, cv2.CV_64F).var() / 300, 1)
    expo = 1 - min(abs(mean - 125) / 125, 1)
    contrast = min(std / 60, 1)
    sat = min(float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()) / 110, 1)
    faces = FACE.detectMultiScale(g, 1.2, 5, minSize=(w // 12, w // 12))
    face = 0.0
    if len(faces):  # a face touching the frame edge looks cropped
        face = 1.0 if all(x > w * .02 and y > h * .02 and x + fw < w * .98 and y + fh < h * .98 for x, y, fw, fh in faces) else 0.2
    e = cv2.Canny(g, 80, 160)
    comp = min((e[h // 5:4 * h // 5, w // 5:4 * w // 5].mean() / (e.mean() + 1e-6)) / 1.3, 1)  # detail sits inside the frame
    s = .30 * sharp + .15 * expo + .12 * contrast + .08 * sat + .15 * comp + .20 * face
    if nxt is not None and nxt.shape == img.shape:
        h1 = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        h2 = cv2.calcHist([nxt], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        if cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL) < 0.6:
            s *= 0.5  # likely a cut or transition
    return round(float(s), 3)


S, A, O = "STRING", "ARRAY", "OBJECT"
SCHEMA = {
    "type": O,
    "properties": {
        "title": {"type": S}, "title_alt": {"type": S}, "title_options": {"type": A, "items": {"type": S}},
        "description": {"type": S}, "hashtags": {"type": A, "items": {"type": S}},
        "audience": {"type": S}, "category": {"type": S}, "summary": {"type": S},
        "setting": {"type": S}, "main_subjects": {"type": A, "items": {"type": S}},
        "activity": {"type": S}, "mood_style": {"type": S},
        "important_moments": {"type": A, "items": {"type": O, "properties": {"t": {"type": "NUMBER"}, "what": {"type": S}}, "required": ["t", "what"]}},
        "reels_suitable": {"type": "BOOLEAN"}, "reels_reason": {"type": S},
        "has_text_overlay": {"type": "BOOLEAN"}, "has_logo_or_watermark": {"type": "BOOLEAN"},
        "content_flags": {"type": A, "items": {"type": S}},
        "uncertain": {"type": "BOOLEAN"}, "confidence": {"type": "NUMBER"},
    },
    "required": ["title", "title_alt", "description", "hashtags", "audience", "summary", "reels_suitable", "uncertain", "content_flags"],
}


def gemini(src, info, req, tmp):
    proxy = os.path.join(tmp, "proxy.mp4")  # small copy for upload; the original is never changed
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", "scale=-2:'min(480,ih)',fps=4", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "34", "-c:a", "aac", "-b:a", "48k", "-ac", "1", "-movflags", "+faststart", proxy],
        check=True, timeout=1200,
    )
    p = req.prefs
    lang = "Bangla (Bengali script)" if p.get("language") == "bn" else "English"
    prompt = f"""You are preparing a video for a Facebook Page. Watch the video and listen to its audio.
Describe only what is visible or audible. Never invent people, names, places or events. If you are unsure about something, say so and set uncertain=true.
Write every text field in {lang}. Tone: {p.get('tone') or 'friendly'}. Target audience: {p.get('audience') or 'general'}. Caption length: {p.get('caption_length') or 'medium'}. Page brand (do not force a mention): {p.get('brand') or 'none'}.
Titles must be accurate, not misleading clickbait. Give {p.get('hashtag_count', 5)} relevant hashtags without the # sign and no unrelated trending tags.
The video is {info['duration']:.0f}s long, {info['width']}x{info['height']}. important_moments use seconds from the start of the video.
reels_suitable: judge format, length, hook and clarity. List anything sensitive, violent, adult, or that looks like third-party copyrighted material (music, logos, film clips) in content_flags. You cannot establish ownership; only note what looks risky."""
    f = upload(proxy)
    try:
        body = {
            "contents": [{"parts": [{"file_data": {"file_uri": f["uri"], "mime_type": "video/mp4"}}, {"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA, "temperature": 0.4},
        }
        r = requests.post(f"{G}/v1beta/models/{MODEL}:generateContent", headers=GH, json=body, timeout=600)
        if r.status_code == 429:
            raise Quota()
        if 400 <= r.status_code < 500:
            raise Bad(f"Gemini rejected this video ({r.status_code}).")
        r.raise_for_status()
        try:
            return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
        except (KeyError, IndexError, ValueError):
            raise Bad("Gemini could not analyze this video.")
    finally:
        requests.delete(f"{G}/v1beta/{f['name']}", headers=GH, timeout=30)


def upload(path):
    size = os.path.getsize(path)
    r = requests.post(
        f"{G}/upload/v1beta/files",
        headers={**GH, "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                 "X-Goog-Upload-Header-Content-Length": str(size), "X-Goog-Upload-Header-Content-Type": "video/mp4"},
        json={"file": {"display_name": "avm-proxy"}}, timeout=60,
    )
    if r.status_code == 429:
        raise Quota()
    r.raise_for_status()
    with open(path, "rb") as fh:
        r2 = requests.post(r.headers["x-goog-upload-url"],
                           headers={"Content-Length": str(size), "X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"},
                           data=fh, timeout=900)
    r2.raise_for_status()
    f = r2.json()["file"]
    for _ in range(60):  # wait until Gemini finishes processing the file
        st = requests.get(f"{G}/v1beta/{f['name']}", headers=GH, timeout=30).json()
        if st.get("state") == "ACTIVE":
            return st
        if st.get("state") == "FAILED":
            raise Bad("Gemini could not process this video.")
        time.sleep(3)
    raise RuntimeError("Timed out waiting for Gemini to process the file.")
