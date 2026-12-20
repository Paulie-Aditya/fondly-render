"""Render one Fondly film.

    python render.py ORDER_ID            # fetch the order from the site, render, upload, mark done
    python render.py --local DIR NAME    # offline test: photos in DIR, writes DIR/film.mp4

Env: SITE_URL, RENDER_SECRET (site mode); HF_CREDENTIALS="key_id:key_secret" (optional:
without it, photos stay unpainted and nothing is animated, which is useful for testing).
"""
import argparse
import base64
import concurrent.futures as cf
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps, features

import music

HERE = Path(__file__).parent
FONTS = HERE / "fonts"
MODELS = Path(os.environ.get("KOKORO_DIR", HERE / "models"))
W, H, FPS = 1080, 1920, 30
XF = 0.7  # crossfade seconds
SR = music.SR
HF = "https://api.higgsfield.ai"
MAX_ANIMATED = int(os.environ.get("MAX_ANIMATED", "4"))  # the site's spec overrides this per order

# Title/end card text per language. Narration language comes from the site's script.
CARD = {
    "en": {"film_for": "a film for {name}", "starring": "starring {name}", "forever": "Forever loved.", "favorite": "Our favorite.",
           "with_love": "with love, {who}", "next_year": "Here's to 2027.", "to_us": "Here's to us.", "since": "since {since}"},
    "de": {"film_for": "ein Film für {name}", "starring": "mit {name}", "forever": "Für immer geliebt.", "favorite": "Unser Liebling.",
           "with_love": "in Liebe, {who}", "next_year": "Auf 2027.", "to_us": "Auf uns.", "since": "seit {since}"},
    "fr": {"film_for": "un film pour {name}", "starring": "avec {name}", "forever": "Aimé pour toujours.", "favorite": "Notre préféré.",
           "with_love": "avec amour, {who}", "next_year": "À 2027.", "to_us": "À nous.", "since": "depuis {since}"},
    "es": {"film_for": "una película para {name}", "starring": "protagonizada por {name}", "forever": "Siempre en nuestro corazón.",
           "favorite": "Nuestro favorito.", "with_love": "con cariño, {who}", "next_year": "Por 2027.", "to_us": "Por nosotros.", "since": "desde {since}"},
    "it": {"film_for": "un film per {name}", "starring": "con {name}", "forever": "Amato per sempre.", "favorite": "Il nostro preferito.",
           "with_love": "con amore, {who}", "next_year": "Al 2027.", "to_us": "A noi.", "since": "dal {since}"},
    "nl": {"film_for": "een film voor {name}", "starring": "met {name}", "forever": "Voor altijd geliefd.", "favorite": "Onze favoriet.",
           "with_love": "met liefde, {who}", "next_year": "Op 2027.", "to_us": "Op ons.", "since": "sinds {since}"},
    "hi": {"film_for": "{name} के लिए एक फ़िल्म", "starring": "{name} के साथ", "forever": "हमेशा दिल में।", "favorite": "हमारा सबसे प्यारा।",
           "with_love": "ढेर सारे प्यार के साथ, {who}", "next_year": "2027 के नाम।", "to_us": "हमारे नाम।", "since": "{since} से"},
}
# Kokoro fallback voices for languages it supports (German and Dutch need ElevenLabs).
KOKORO = {"en": ("af_heart", "en-us"), "es": ("ef_dora", "es"), "fr": ("ff_siwis", "fr-fr"), "it": ("if_sara", "it"),
          "hi": ("hf_alpha", "hi")}

# Scripts our Latin fonts can't draw: text is set in a fallback font with complex shaping (raqm, needs fribidi).
SCRIPT_LANG = "en"
DEVANAGARI_FONTS = [os.environ.get("DEVANAGARI_FONT", ""),
                    "/usr/share/fonts/truetype/noto/NotoSerifDevanagari-Regular.ttf",
                    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
                    "/System/Library/Fonts/Kohinoor.ttc",
                    "/System/Library/Fonts/Supplemental/ITFDevanagari.ttc"]


def set_script_lang(lang):
    global SCRIPT_LANG
    SCRIPT_LANG = lang or "en"

MOTION_PROMPT = {
    "pet": "Gentle, natural motion: the animal breathes, blinks and softly moves its head, fur stirs slightly, "
    "warm light flickers, slow cinematic push-in. Keep the painted storybook style and the animal exactly as it is.",
    "year": "Gentle, natural motion: people breathe, smile and move subtly, hair and fabric stir, light shimmers, "
    "slow cinematic push-in. Keep the painted storybook style and every face exactly as it is.",
    "us": "Gentle, natural motion: people breathe, smile and move subtly, hair and fabric stir, light shimmers, "
    "slow cinematic push-in. Keep the painted storybook style and every face exactly as it is.",
}


PUBLIC_LOGS = os.environ.get("PUBLIC_LOGS") == "1"


def log(*a):
    """In PUBLIC_LOGS mode (the public render repo, whose Actions logs anyone can read) only the step name and
    plain numbers are printed: never names, scripts, URLs, order ids, paths or tracebacks."""
    if PUBLIC_LOGS:
        head = a[0] if a and isinstance(a[0], str) and len(a[0]) < 40 and "/" not in a[0] and "http" not in a[0] else "…"
        a = (head, *[x for x in a[1:] if isinstance(x, (int, float))])
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------- site API ----------------
class Site:
    def __init__(self, order_id):
        self.base = os.environ["SITE_URL"].rstrip("/")
        self.h = {"authorization": f"Bearer {os.environ['RENDER_SECRET']}"}
        self.id = order_id

    def get(self):
        r = requests.get(f"{self.base}/api/render/{self.id}", headers=self.h, timeout=30)
        r.raise_for_status()
        return r.json()

    def post(self, path, body=None):
        r = requests.post(f"{self.base}/api/render/{self.id}{path}", headers=self.h, json=body or {}, timeout=120)
        r.raise_for_status()
        return r.json()

    def upload(self, path: Path, name, ctype):
        with open(path, "rb") as f:
            r = requests.put(
                f"{self.base}/api/render/{self.id}/upload/{name}",
                headers={**self.h, "content-type": ctype},
                data=f,
                timeout=600,
            )
        r.raise_for_status()
        return r.json()


# ---------------- Higgsfield ----------------
def hf_headers():
    return {"authorization": f"Key {os.environ['HF_CREDENTIALS']}", "content-type": "application/json"}


def hf_run(endpoint, body, timeout=900):
    for attempt in range(6):
        r = requests.post(f"{HF}/{endpoint}", headers=hf_headers(), json=body, timeout=60)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("retry-after", "10")))
            continue
        r.raise_for_status()
        break
    else:
        raise RuntimeError("higgsfield queue full")
    rid = r.json()["request_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(5)
        try:
            s = requests.get(f"{HF}/requests/{rid}/status", headers=hf_headers(), timeout=30)
        except requests.RequestException:
            continue  # a dropped connection while polling is not a failed job
        if s.status_code >= 500:
            continue
        s.raise_for_status()
        j = s.json()
        if j["status"] == "completed":
            return j
        if j["status"] in ("failed", "nsfw", "canceled"):
            raise RuntimeError(f"higgsfield {endpoint} {j['status']}")
    raise TimeoutError(f"higgsfield {endpoint} timed out")


def download(url, path: Path):
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
    return path


# ---------------- images ----------------
def font(name, size, weight=None):
    if SCRIPT_LANG == "hi":
        path = next((p for p in DEVANAGARI_FONTS if p and Path(p).exists()), None)
        if not path:
            raise RuntimeError("no Devanagari font found (install fonts-noto-core or set DEVANAGARI_FONT)")
        if not features.check("raqm"):
            raise RuntimeError("Hindi text needs Pillow with raqm (install libfribidi)")
        return ImageFont.truetype(path, int(size * 0.92), layout_engine=ImageFont.Layout.RAQM)
    f = ImageFont.truetype(str(FONTS / name), size)
    if weight:
        try:
            axes = f.get_variation_axes()
            vals = []
            for a in axes:
                nm = a.get("name", b"")
                nm = nm.decode() if isinstance(nm, bytes) else str(nm)
                if nm.lower().startswith("weight"):
                    vals.append(weight)
                elif nm.lower().startswith("optical"):
                    vals.append(min(a["maximum"], max(a["minimum"], size / 2)))
                else:
                    vals.append(a.get("default", a["minimum"]))
            f.set_variation_by_axes(vals)
        except Exception:
            pass
    return f


def to_canvas(src: Path, dst: Path, scale=2):
    """Make a 9:16 image at scale× output size: cover-crop if close to 9:16, else blurred backdrop."""
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    cw, ch = W * scale, H * scale
    ar, target = im.width / im.height, W / H
    if abs(ar - target) / target < 0.18:
        out = ImageOps.fit(im, (cw, ch), Image.LANCZOS)
    else:
        bg = ImageOps.fit(im, (cw, ch), Image.LANCZOS).filter(ImageFilter.GaussianBlur(60))
        bg = Image.blend(bg, Image.new("RGB", bg.size, (30, 22, 18)), 0.35)
        fg = ImageOps.contain(im, (cw, int(ch * 0.78)), Image.LANCZOS)
        bg.paste(fg, ((cw - fg.width) // 2, (ch - fg.height) // 2))
        out = bg
    out.save(dst, quality=92)
    return dst


def wrap(draw, text, fnt, maxw):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if draw.textlength(t, font=fnt) <= maxw:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


def caption_png(text, dst: Path):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # bottom gradient
    grad = Image.new("L", (1, H))
    for y in range(H):
        a = 0 if y < H * 0.55 else int(170 * ((y - H * 0.55) / (H * 0.45)) ** 1.4)
        grad.putpixel((0, y), a)
    shade = Image.new("RGBA", (W, H), (20, 12, 8, 255))
    shade.putalpha(grad.resize((W, H)))
    im = Image.alpha_composite(im, shade)
    d = ImageDraw.Draw(im)
    fnt = font("Fraunces.ttf", 60, weight=500)
    lines = wrap(d, text, fnt, W - 160)
    lh = 76
    y = H - 300 - lh * len(lines)
    for ln in lines:
        tw = d.textlength(ln, font=fnt)
        x = (W - tw) / 2
        d.text((x + 2, y + 3), ln, font=fnt, fill=(0, 0, 0, 120))
        d.text((x, y), ln, font=fnt, fill=(255, 250, 242, 255))
        y += lh
    im.save(dst)
    return dst


def card_png(bg_img: Path, title, subtitle, dst: Path, small=None):
    bg = Image.open(bg_img).convert("RGB").resize((W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(28))
    bg = Image.blend(bg, Image.new("RGB", (W, H), (28, 20, 16)), 0.55)
    d = ImageDraw.Draw(bg)
    tf = font("Fraunces-Italic.ttf", 104, weight=500)
    sf_ = font("Inter.ttf", 40, weight=400)
    lines = wrap(d, title, tf, W - 180)
    y = H / 2 - (len(lines) * 120) / 2 - 30
    for ln in lines:
        d.text(((W - d.textlength(ln, font=tf)) / 2, y), ln, font=tf, fill=(255, 248, 238))
        y += 120
    if subtitle:
        y += 30
        d.text(((W - d.textlength(subtitle, font=sf_)) / 2, y), subtitle, font=sf_, fill=(240, 222, 205))
    if small:
        f3 = font("Fraunces.ttf", 34, weight=500)
        d.text(((W - d.textlength(small, font=f3)) / 2, H - 170), small, font=f3, fill=(235, 205, 185))
    bg.save(dst, quality=93)
    return dst


# ---------------- video ----------------
def ff(*args):
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *map(str, args)]
    subprocess.run(cmd, check=True)


def probe_duration(p: Path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(p)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p", "-r", FPS, "-an"]


def still_scene(img: Path, dur, i, out: Path, caption: Path | None):
    F = int(round(dur * FPS))
    zin = i % 2 == 0
    z = f"1+0.10*on/{F}" if zin else f"1.10-0.10*on/{F}"
    dx = ["0", "40*on/" + str(F), "-40*on/" + str(F)][i % 3]
    vf = (
        f"scale={W*2}:{H*2},zoompan=z='{z}':x='iw/2-(iw/zoom/2)+{dx}':y='ih/2-(ih/zoom/2)':d={F}:s={W}x{H}:fps={FPS},"
        f"trim=duration={dur},setpts=PTS-STARTPTS"
    )
    scene(["-loop", "1", "-i", img], vf, dur, out, caption)


def clip_scene(clip: Path, dur, out: Path, caption):
    cd = probe_duration(clip)
    base = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}"
    if dur > cd * 1.4 + 0.4:
        # long scene (few photos, two-sentence lines): play forward then gently back instead of freezing on the last frame
        cd *= 2
        base += ",split[fw][bw];[bw]reverse[rv];[fw][rv]concat=n=2:v=1:a=0"
    slow = min(max(dur / cd, 1.0), 1.4)
    vf = (
        f"{base},setpts={slow:.4f}*(PTS-STARTPTS),fps={FPS},"
        f"tpad=stop_mode=clone:stop_duration={max(0, dur - cd * slow) + 0.1:.3f},trim=duration={dur},setpts=PTS-STARTPTS"
    )
    scene(["-i", clip], vf, dur, out, caption)


def scene(inputs, vf, dur, out: Path, caption):
    """caption: one PNG for the whole scene, or a list of (PNG, chars) shown one after another, timed by length."""
    caps = caption if isinstance(caption, list) else ([(caption, 1)] if caption else [])
    if not caps:
        ff(*inputs, "-vf", vf + ",format=yuv420p", "-t", dur, *ENC, out)
        return
    weights = [max(1, n) for _, n in caps]
    tot, t0, spans = sum(weights), 0.3, []
    for w in weights:
        span = (dur - 0.6) * w / tot
        spans.append((t0, t0 + span))
        t0 += span
    fc, prev, args = f"[0:v]{vf}[b0];", "b0", []
    for k, ((c, _), (a, b)) in enumerate(zip(caps, spans)):
        fin = a + 0.2 if k else 0.5
        fc += (f"[{k + 1}:v]format=rgba,fade=in:st={fin:.2f}:d=0.5:alpha=1,fade=out:st={max(fin + 0.6, b - 0.6):.2f}:d=0.5:alpha=1[c{k}];"
               f"[{prev}][c{k}]overlay=0:0:shortest=1[b{k + 1}];")
        prev = f"b{k + 1}"
        args += ["-loop", "1", "-t", dur, "-i", c]
    fc += f"[{prev}]format=yuv420p[v]"
    ff(*inputs, *args, "-filter_complex", fc, "-map", "[v]", "-t", dur, *ENC, out)


def captions_for(text, work: Path, i):
    """Long two-sentence lines become two subtitles, so the screen never fills with text."""
    text = re.sub(r"\s*\[[^\]]*\]\s*", " ", text).strip()  # voice delivery tags ([softly]) are heard, not shown
    parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", text.strip()) if p.strip()]
    if len(text) >= 90 and len(parts) < 2:
        # one long sentence: break at the comma or dash nearest the middle
        cuts = [m.end() for m in re.finditer(r"[,;:—–]\s*", text) if 0.3 < m.end() / len(text) < 0.7]
        if cuts:
            c = min(cuts, key=lambda x: abs(x - len(text) / 2))
            parts = [text[:c].strip(), text[c:].strip()]
    if len(text) < 90 or len(parts) < 2:
        parts = [text]
    elif len(parts) > 2:
        mid = len(parts) // 2
        parts = [" ".join(parts[:mid]), " ".join(parts[mid:])]
    out = []
    for k, t in enumerate(parts):
        out.append((caption_png(t, work / f"cap{i}_{k}.png"), len(t)))
    return out


def join(scenes: list[Path], durs: list[float], audio: Path, out: Path):
    inputs = []
    for s in scenes:
        inputs += ["-i", s]
    parts, prev, acc = [], "[0:v]", durs[0]
    for i in range(1, len(scenes)):
        off = acc - XF
        lab = f"[x{i}]"
        parts.append(f"{prev}[{i}:v]xfade=transition=fade:duration={XF}:offset={off:.3f}{lab}")
        prev = lab
        acc = off + durs[i]
    fc = ";".join(parts) + f";{prev}format=yuv420p[v]" if parts else "[0:v]format=yuv420p[v]"
    ff(
        *inputs, "-i", audio, "-filter_complex", fc, "-map", "[v]", "-map", f"{len(scenes)}:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", FPS,
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", "-shortest", out,
    )


# ---------------- voice ----------------
_kokoro = None
ELEVEN_VOICE = {
    # premade ElevenLabs voices; override with ELEVEN_VOICE_PET / ELEVEN_VOICE_YEAR
    "pet": os.environ.get("ELEVEN_VOICE_PET", "JBFqnCBsd6RMkjVDRZzb"),  # George: warm storyteller
    "year": os.environ.get("ELEVEN_VOICE_YEAR", "XrExE9yKIg1WjnnlVkGX"),  # Matilda: warm, friendly
    "us": os.environ.get("ELEVEN_VOICE_US", "XrExE9yKIg1WjnnlVkGX"),  # Matilda: warm, friendly
}


def eleven(text, kind, prev_text=None, next_text=None):
    """ElevenLabs TTS as float32 mono at SR. Returns None if not configured or on failure."""
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        return None
    body = {
        "text": text,
        "model_id": os.environ.get("ELEVEN_MODEL", "eleven_multilingual_v2"),
        "voice_settings": {"stability": 0.55, "similarity_boost": 0.8, "style": 0.25, "use_speaker_boost": True},
    }
    if prev_text:
        body["previous_text"] = prev_text
    if next_text:
        body["next_text"] = next_text
    for attempt in range(3):
        try:
            r = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE[kind]}",
                params={"output_format": "pcm_24000"},
                headers={"xi-api-key": key, "content-type": "application/json"},
                json=body,
                timeout=90,
            )
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            a = np.frombuffer(r.content, dtype="<i2").astype(np.float32) / 32768.0
            if SR != 24000:
                x = np.linspace(0, len(a), int(len(a) * SR / 24000), endpoint=False)
                a = np.interp(x, np.arange(len(a)), a).astype(np.float32)
            nz = np.where(np.abs(a) > 0.01)[0]
            if len(nz):
                a = a[max(0, nz[0] - 200): nz[-1] + 1200]
            return a
        except Exception as e:
            log("elevenlabs failed:", e)
            time.sleep(2)
    return None


def _pcm(b64):
    a = np.frombuffer(base64.b64decode(b64), dtype="<i2").astype(np.float32) / 32768.0
    if SR != 24000:
        x = np.linspace(0, len(a), int(len(a) * SR / 24000), endpoint=False)
        a = np.interp(x, np.arange(len(a)), a).astype(np.float32)
    return a


def _trim(a, lead=200, tail=1200):
    nz = np.where(np.abs(a) > 0.01)[0]
    return a[max(0, nz[0] - lead): nz[-1] + tail] if len(nz) else a


def eleven_story(lines, kind, mood):
    """The whole narration as ONE continuous take, cut back into lines by ElevenLabs' character timings.
    One take keeps a storyteller's natural rhythm and intonation across lines (per-line clips sound robotic).
    Returns one float32 array per line, or None so the caller can fall back to per-line TTS."""
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key or not lines:
        return None
    model = os.environ.get("ELEVEN_STORY_MODEL", "eleven_v3")
    tag = {"memorial": "[gently] ", "warm": "[warmly] "}.get(mood, "") if model == "eleven_v3" else ""
    if lines[0].startswith("["):
        tag = ""  # the script already opens with its own delivery tag
    text, spans = tag, []
    for i, t in enumerate(lines):
        if i:
            text += " "
        spans.append((len(text), len(text) + len(t)))
        text += t
    settings = {"stability": 0.0, "similarity_boost": 0.8} if model == "eleven_v3" else {
        "stability": 0.35, "similarity_boost": 0.8, "style": 0.45, "use_speaker_boost": True, "speed": 0.94}
    for attempt in range(3):
        try:
            r = requests.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE[kind]}/with-timestamps",
                params={"output_format": "pcm_24000"},
                headers={"xi-api-key": key, "content-type": "application/json"},
                json={"text": text, "model_id": model, "voice_settings": settings},
                timeout=180,
            )
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            a = _pcm(j["audio_base64"])
            al = j.get("alignment") or {}
            st, en = al.get("character_start_times_seconds") or [], al.get("character_end_times_seconds") or []
            if len(st) != len(text):
                log("elevenlabs story: alignment mismatch", len(st), len(text))
                return None
            # cut halfway through the pause between lines, so no breath or word end is clipped
            bounds = [0.0]
            for (s0, e0), (s1, _) in zip(spans, spans[1:]):
                bounds.append((en[e0 - 1] + st[s1]) / 2)
            bounds.append(len(a) / SR)
            out = [_trim(a[int(b0 * SR): int(b1 * SR)]) for b0, b1 in zip(bounds, bounds[1:])]
            if any(len(o) < SR * 0.6 for o in out):
                log("elevenlabs story: a line came out too short")
                return None
            log(f"narration: one take, {model}, {len(a) / SR:.1f}s")
            return out
        except Exception as e:
            log("elevenlabs story failed:", e)
            time.sleep(2)
    return None


def thumb_b64(path, size=448):
    """Small JPEG as base64, so the script writer can see what is in each photo."""
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        im.thumbnail((size, size))
        import io
        b = io.BytesIO()
        im.save(b, "JPEG", quality=80)
        return base64.b64encode(b.getvalue()).decode()
    except Exception as e:
        log("thumb failed:", e)
        return None


def tts(text, voice, speed, klang="en-us"):
    global _kokoro
    if _kokoro is None:
        from kokoro_onnx import Kokoro

        _kokoro = Kokoro(str(MODELS / "kokoro-v1.0.onnx"), str(MODELS / "voices-v1.0.bin"))
    clean = text.replace("\u2011", "-").replace("—", ", ").replace("–", ", ").replace("*", "")
    a, sr = _kokoro.create(clean, voice=voice, speed=speed, lang=klang)
    a = np.asarray(a, dtype=np.float32)
    if sr != SR:
        x = np.linspace(0, len(a), int(len(a) * SR / sr), endpoint=False)
        a = np.interp(x, np.arange(len(a)), a).astype(np.float32)
    nz = np.where(np.abs(a) > 0.01)[0]
    if len(nz):
        a = a[max(0, nz[0] - 200): nz[-1] + 1200]
    return a


# ---------------- main ----------------
def render(order, photos_local: list[Path], work: Path, script_fn, painted_urls_fn=None, spec=None):
    spec = spec or {}
    lang = spec.get("lang") or order.get("lang") or "en"
    set_script_lang(lang)
    max_animated = int(spec.get("animate", MAX_ANIMATED))
    kind = order["kind"]
    d = json.loads(order.get("details") or "{}")
    n = len(photos_local)
    use_hf = bool(os.environ.get("HF_CREDENTIALS")) and painted_urls_fn is not None

    # 1) Paint every photo (storybook style), in parallel.
    painted: list[Path] = [None] * n
    painted_url: list[str | None] = [None] * n
    if use_hf:
        urls = painted_urls_fn()  # public URLs of the originals

        def paint(i):
            if i == 0 and order.get("preview_key"):
                u = f"{os.environ['SITE_URL'].rstrip('/')}/media/{order['preview_key']}"
            else:
                j = hf_run("alibaba/qwen-image-3/edit", {
                    "prompt": order["_style_prompt"], "image_urls": [urls[i]], "aspect_ratio": "9:16", "resolution": "2k",
                })
                u = j["images"][0]["url"]
            p = download(u, work / f"painted{i}.png")
            return i, p, u

        with cf.ThreadPoolExecutor(6) as ex:
            for fut in cf.as_completed([ex.submit(paint, i) for i in range(n)]):
                try:
                    i, p, u = fut.result()
                    painted[i], painted_url[i] = p, u
                except Exception as e:
                    log("paint failed, using original:", e)
    for i in range(n):
        src = painted[i] or photos_local[i]
        painted[i] = to_canvas(src, work / f"canvas{i}.jpg")
    log("painted", n)

    # 2) Narration script.
    s = script_fn(n, [thumb_b64(p) for p in photos_local[:n]])
    title, lines = s["title"], s["lines"]
    log("script:", title, lines)

    # 3) Animate a few key scenes.
    clips: dict[int, Path] = {}
    if use_hf and max_animated > 0:
        k = min(max_animated, n)
        picks = sorted({0, n - 1, *[round(x) for x in np.linspace(0, n - 1, k + 2)[1:-1]]})[:k]

        tz = d.get("teaser") or {}

        def animate(i):
            if i == 0 and tz.get("clip_key") and order.get("preview_key"):
                # the moving preview already animated the first painted photo: reuse it
                return i, download(f"{os.environ['SITE_URL'].rstrip('/')}/media/{tz['clip_key']}", work / "clip0.mp4")
            if not painted_url[i]:
                return i, None
            j = hf_run("kling-video/v3.0/std/image-to-video", {
                "image_url": painted_url[i], "prompt": MOTION_PROMPT[kind], "duration": 5, "sound": "off",
            })
            return i, download(j["video"]["url"], work / f"clip{i}.mp4")

        with cf.ThreadPoolExecutor(4) as ex:
            for fut in cf.as_completed([ex.submit(animate, i) for i in picks]):
                try:
                    i, p = fut.result()
                    if p:
                        clips[i] = p
                except Exception as e:
                    log("animate failed, using still:", e)
    log("animated", sorted(clips))

    # 4) Voice.
    voice, klang = KOKORO.get(lang, (None, None))
    speed = 0.9 if kind == "pet" else 0.97
    voices = eleven_story(lines, kind, "memorial" if d.get("passed") else "warm") or []
    for i, t in enumerate(lines if not voices else []):
        a = eleven(t, kind, lines[i - 1] if i else None, lines[i + 1] if i + 1 < len(lines) else None)
        if a is None:
            if not voice:
                raise RuntimeError(f"ElevenLabs narration failed and there is no offline voice for '{lang}'")
            a = tts(t, voice, speed, klang)
        voices.append(a)
    durs = [max(5.2, len(v) / SR + 1.6) for v in voices]

    # 5) Cards.
    C = CARD.get(lang, CARD["en"])
    if kind == "pet":
        sub = d.get("years") if d.get("passed") and d.get("years") else C["film_for" if d.get("passed") else "starring"].format(name=order["name"])
        end_title = C["forever"] if d.get("passed") else C["favorite"]
        end_sub = C["with_love"].format(who=d["from"]) if d.get("from") else ""
    elif kind == "us":
        since = str(d.get("since") or "").strip()[:24]
        sub = C["since"].format(since=since) if since else ""
        end_title = C["to_us"]
        end_sub = C["with_love"].format(who=d["from"]) if d.get("from") else ""
    else:
        sub = "2026"
        end_title = C["next_year"]
        end_sub = ""
    title_card = card_png(painted[0], title, sub, work / "title.jpg")
    end_card = card_png(painted[-1], end_title, end_sub, work / "end.jpg", small="made with fondly")

    # 6) Scenes.
    scenes, sdurs = [], []
    TITLE_D, END_D = 3.4, 4.0
    still_scene(title_card, TITLE_D, 1, work / "s_title.mp4", None)
    scenes.append(work / "s_title.mp4"); sdurs.append(TITLE_D)
    for i in range(n):
        cap = captions_for(lines[i], work, i)
        out = work / f"s{i}.mp4"
        if i in clips:
            try:
                clip_scene(clips[i], durs[i], out, cap)
            except subprocess.CalledProcessError:
                still_scene(painted[i], durs[i], i, out, cap)
        else:
            still_scene(painted[i], durs[i], i, out, cap)
        scenes.append(out); sdurs.append(durs[i])
        log("scene", i + 1, "/", n)
    still_scene(end_card, END_D, 0, work / "s_end.mp4", None)
    scenes.append(work / "s_end.mp4"); sdurs.append(END_D)

    # 7) Audio: music bed + narration, ducked.
    total = sum(sdurs) - XF * (len(sdurs) - 1)
    mood = "tender" if kind == "pet" or d.get("tone") != "funny" else "bright"
    bed = music.make_bed(total + 0.5, mood=mood, seed=abs(hash(order["id"])) % 1000)
    narr = np.zeros_like(bed)
    t = sdurs[0] - XF
    for i, v in enumerate(voices):
        st = int((t + 0.55) * SR)
        e = min(len(narr), st + len(v))
        narr[st:e] += v[: e - st]
        t += sdurs[i + 1] - XF
    env = np.convolve((np.abs(narr) > 0.005).astype(np.float32), np.ones(int(0.35 * SR)) / int(0.35 * SR), mode="same")
    env = np.clip(env * 3, 0, 1)
    mix = bed * (0.42 - 0.24 * env) + narr * 0.95
    mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.92
    wav = work / "mix.wav"
    sf.write(wav, mix, SR)

    film = work / "film.mp4"
    join(scenes, sdurs, wav, film)
    log("film", film, f"{probe_duration(film):.1f}s")
    return film, title


def run_queue(max_orders=6, budget_s=40 * 60):
    """Pull mode: claim paid orders from the site one by one until the queue is empty (or time runs out)."""
    base = os.environ["SITE_URL"].rstrip("/")
    h = {"authorization": f"Bearer {os.environ['RENDER_SECRET']}"}
    t0, n, failed = time.time(), 0, 0
    while n < max_orders and time.time() - t0 < budget_s:
        r = requests.post(f"{base}/api/render/claim", headers=h, timeout=30)
        if not r.ok:
            log("claim failed", r.status_code)
            sys.exit(1)
        oid = r.json().get("id")
        if not oid:
            log("queue empty")
            break
        n += 1
        log("claimed order", n)
        if not run_order(oid, exit_on_fail=False):
            failed += 1
            log("order failed (details sent to the site)", n)
    log("rendered", n - failed, "failed", failed)


def run_order(order_id, exit_on_fail=True):
    site = Site(order_id)
    try:
        data = site.get()
        order = data["order"]
        order["_style_prompt"] = data["style_prompt"]
        if order["status"] == "done":
            log("already done")
            return True
        site.post("/start")
        work = Path(tempfile.mkdtemp(prefix="fondly-"))
        photos = [download(u, work / f"photo{i}.jpg") for i, u in enumerate(data["photos"])]
        film, _ = render(
            order, photos, work,
            script_fn=lambda n, thumbs: site.post("/script", {"scenes": n, "thumbs": thumbs}),
            painted_urls_fn=lambda: data["photos"],
            spec=data.get("spec"),
        )
        up = site.upload(film, "film.mp4", "video/mp4")
        site.post("/done", {"film_key": up["key"]})
        log("done", up["url"])
        return True
    except Exception:
        tb = traceback.format_exc()
        log(tb)
        try:
            site.post("/fail", {"error": tb[-1800:]})
        except Exception:
            pass
        if exit_on_fail:
            sys.exit(1)
        return False


def run_local(folder, name, kind="pet", lang="en"):
    folder = Path(folder)
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
    work = folder / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    order = {"id": "local", "kind": kind, "name": name, "details": json.dumps({"from": "the family", "passed": False})}

    def script(n, thumbs=None):
        base = [
            f"This is {name}. And this is the story of how one small life filled a whole home.",
            f"Every morning started the same way: {name}, wide awake, waiting for you.",
            "There were favorite spots, favorite people, and a few things never quite forgiven.",
            f"{name} never needed words to say exactly what they meant.",
            f"Ordinary days were never ordinary with {name} around.",
            f"If you knew {name}, you know. If you didn't, you missed someone special.",
        ]
        if lang == "hi":
            base = [
                f"ये है {name}। और ये कहानी है कि कैसे एक छोटी सी जान ने पूरे घर को भर दिया।",
                f"हर सुबह एक जैसी होती थी: {name}, पूरी तरह जागा हुआ, तुम्हारा इंतज़ार करता हुआ।",
                "कुछ पसंदीदा कोने थे, कुछ पसंदीदा लोग, और कुछ बातें जो कभी माफ़ नहीं हुईं।",
                f"{name} को अपनी बात कहने के लिए कभी शब्दों की ज़रूरत नहीं पड़ी।",
                f"{name} के साथ कोई भी दिन आम नहीं था।",
            ]
            return {"title": f"{name} की कहानी", "lines": [base[min(i, len(base) - 1)] for i in range(n)]}
        return {"title": f"The Story of {name}", "lines": [base[min(i, len(base) - 1)] for i in range(n)]}

    film, _ = render(order, photos, work, script_fn=script, spec={"lang": lang})
    shutil.copy(film, folder / "film.mp4")
    log("wrote", folder / "film.mp4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("order_id", nargs="?")
    ap.add_argument("--next", action="store_true", help="pull mode: render queued paid orders")
    ap.add_argument("--local", nargs=2, metavar=("DIR", "NAME"))
    ap.add_argument("--kind", default="pet")
    ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    if a.next:
        run_queue()
    elif a.local:
        run_local(*a.local, kind=a.kind, lang=a.lang)
    elif a.order_id:
        run_order(a.order_id)
    else:
        ap.print_help()
