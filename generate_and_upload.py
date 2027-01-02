import base64
import json
import os
import re
import subprocess
import textwrap
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

WORK_DIR = Path("build")
WORK_DIR.mkdir(exist_ok=True)


TOPIC_HISTORY_FILE = WORK_DIR / "used_topics.json"

SHAKE_KEYWORDS = (
    "panic", "panicking", "frantic", "meltdown", "shock", "shocked",
    "scream", "screaming", "alarm", "chaos", "explode", "exploding",
    "jaw dropped", "waving", "trembling", "freaking",
)


def should_shake(line: str, action_note: str) -> bool:
    combined = f"{action_note} {line}".lower()
    if any(word in combined for word in SHAKE_KEYWORDS):
        return True
    if combined.count("!") >= 2:
        return True
    words = [w.strip(".,!?\"'") for w in line.split() if len(w) >= 4]
    caps_words = sum(1 for w in words if w.isupper())
    return caps_words >= 2


def load_used_topics() -> list[str]:
    if not TOPIC_HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(TOPIC_HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_used_topic(topic: str) -> None:
    history = load_used_topics()
    if topic not in history:
        history.append(topic)
    TOPIC_HISTORY_FILE.write_text(json.dumps(history[-20:], indent=2), encoding="utf-8")


def fetch_trending_topic() -> str:
    url = "https://trends.google.com/trending/rss?geo=GB"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    used = {t.lower() for t in load_used_topics()}
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        for item in root.findall("./channel/item/title"):
            if item is not None and item.text:
                candidate = item.text.strip()
                if candidate.lower() not in used:
                    save_used_topic(candidate)
                    return candidate
    except Exception as e:
        print(f"Trend fetch fallback due to: {e}")
    fallback = "AI robots trying to understand human coffee orders"
    save_used_topic(fallback)
    return fallback


def generate_script(topic: str, characters: dict) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = f"""
Write a fast, punchy 35-45 second dialogue between Sev (overly dramatic, neurotic retro robot) and Barnaby (blunt, sarcastic, tired London pigeon) reacting to today's topic: {topic}.
Rules:
- Open with an immediate absurd claim or interruption in the very first line (no greetings).
- Keep every line under 14 words so captions stay punchy and readable.
- Give every scene a specific, exaggerated facial expression in action_note (e.g., "jaw dropped in pure panic", "unimpressed side-eye glare", "smug squint", "frantic waving arms").

1. sev: {characters["sev"]["name"]} — {characters["sev"]["role"]}
2. barnaby: {characters["barnaby"]["name"]} — {characters["barnaby"]["role"]}

Today's trending topic: "{topic}"

Return ONLY valid JSON with this exact structure:
{{
  "title": "Catchy short title under 85 chars #Shorts",
  "description": "2-3 sentence summary + credits for Sev & Barnaby + #Shorts",
  "tags": ["Shorts", "comedy", "trending", "animation"],
  "scenes": [
    {{
      "character": "sev",
      "line": "Short spoken line (1-2 sentences)",
      "action_note": "Brief expression or camera angle note"
    }}
  ]
}}
Include 5 to 7 alternating lines between sev and barnaby.
"""
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    text = resp.text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)


def generate_scene_image(char_key: str, char_info: dict, action_note: str, index: int) -> Path:
    out_path = WORK_DIR / f"scene_{index:02d}.png"
    style = (
        "stylized 3D animated short film frame, Pixar-inspired tactile materials, "
        "expressive character acting, vertical 9:16 composition, dramatic lighting, "
        "no text, no speech bubbles, no watermarks"
    )
    full_prompt = f"{char_info['visual_prompt']}, {action_note}, {style}"

    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"

    payload = json.dumps({
        "prompt": full_prompt[:2000],
        "steps": 4,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        b64_image = data["result"]["image"]
        out_path.write_bytes(base64.b64decode(b64_image))
        print(f"Generated scene {index} with Cloudflare FLUX.")
        return out_path
    except Exception as e:
        print(f"Cloudflare image API failed ({e}); creating fallback background for {char_key}.")
        bg_color = "#1f3b5c" if char_key == "sev" else "#4a2c2a"
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=c={bg_color}:s=1080x1920:d=1",
            "-frames:v", "1",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        return out_path


def generate_voice(line: str, voice: str, rate: str, index: int) -> Path:
    out_path = WORK_DIR / f"voice_{index:02d}.mp3"
    cmd = [
        "edge-tts",
        "--voice", voice,
        f"--rate={rate}",
        "--text", line,
        "--write-media", str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def escape_ffmpeg_text(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


def clean_caption_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("—", "-").replace("–", "-")
    text = text.encode("ascii", "ignore").decode("ascii")
    return " ".join(text.split())


def render_caption_png(caption: str, out_png: Path) -> None:
    width, height = 1080, 1920
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    try:
        font = ImageFont.truetype(font_path, 46)
    except OSError:
        font = ImageFont.load_default()

    cleaned = clean_caption_text(caption)
    lines = [line.strip() for line in textwrap.wrap(cleaned, width=26)] or [""]

    line_spacing = 14
    bbox_sample = draw.textbbox((0, 0), "Ag", font=font)
    line_h = max(bbox_sample[3] - bbox_sample[1], 46)
    total_h = len(lines) * line_h + (len(lines) - 1) * line_spacing

    box_x, box_y, box_w, box_h = 60, 1400, 960, 340
    draw.rounded_rectangle(
        [box_x, box_y, box_x + box_w, box_y + box_h],
        radius=24,
        fill=(0, 0, 0, 166),
    )

    y = box_y + (box_h - total_h) // 2
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        line_w = bbox[2] - bbox[0]
        x = (width - line_w) // 2
        draw.text((x + 2, y + 2), line, font=font, fill=(0, 0, 0, 220))
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))
        y += line_h + line_spacing

    img.save(out_png)


def build_clip(
    img_path: Path,
    audio_path: Path,
    caption: str,
    out_path: Path,
    index: int,
    action_note: str = "",
) -> None:
    dur = max(get_audio_duration(audio_path), 1.5)
    frames = int(dur * 30)
    zoom_expr = "min(zoom+0.0016,1.16)" if index % 2 == 0 else "if(eq(on,1),1.16,max(zoom-0.0016,1.0))"

    if should_shake(caption, action_note):
        shake_x = "(iw-iw/zoom)/2 + sin(on*1.4)*14" if index % 2 == 0 else "(iw-iw/zoom)/2 + cos(on*1.1)*10"
        shake_y = "(ih-ih/zoom)/2 + cos(on*1.7)*12"
    else:
        shake_x = "(iw-iw/zoom)/2"
        shake_y = "(ih-ih/zoom)/2"

    caption_png = WORK_DIR / f"caption_{index:02d}.png"
    render_caption_png(caption, caption_png)

    filter_complex = (
        f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
        f"zoompan=z='{zoom_expr}':x='{shake_x}':y='{shake_y}':d={frames}:s=1080x1920:fps=30[bg];"
        f"[2:v]loop=loop=-1:size=1:start=0,setpts=N/30/TB[cap];"
        f"[bg][cap]overlay=0:0:shortest=1,format=yuv420p[v]"
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(img_path),
        "-i", str(audio_path),
        "-i", str(caption_png),
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)


def concat_clips(clip_paths: list[Path], final_path: Path) -> None:
    list_file = WORK_DIR / "clips.txt"
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in clip_paths), encoding="utf-8")
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-movflags", "+faststart",
        str(final_path),
    ]
    subprocess.run(cmd, check=True)


def upload_to_youtube(video_path: Path, meta: dict) -> str:
    creds = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": meta["title"][:100],
            "description": meta["description"][:4900],
            "tags": meta.get("tags", ["Shorts", "comedy"])[:15],
            "categoryId": "24",  # Entertainment
        },
        "status": {
            "privacyStatus": "private",  # Switch to "public" after YouTube API audit
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }
    media = MediaFileUpload(str(video_path), mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    res = req.execute()
    return res["id"]


def main() -> None:
    characters = json.loads(Path("characters.json").read_text(encoding="utf-8"))
    topic = fetch_trending_topic()
    print(f"Trending topic: {topic}")

    script = generate_script(topic, characters)
    clips = []

    for i, scene in enumerate(script["scenes"]):
        char_key = scene["character"].lower()
        if char_key not in characters:
            char_key = "sev" if i % 2 == 0 else "barnaby"
        char_info = characters[char_key]

        img_path = generate_scene_image(char_key, char_info, scene.get("action_note", ""), i)
        audio_path = generate_voice(scene["line"], char_info["voice"], char_info["speech_rate"], i)
        clip_path = WORK_DIR / f"clip_{i:02d}.mp4"
        build_clip(
            img_path,
            audio_path,
            scene["line"],
            clip_path,
            i,
            action_note=scene.get("action_note", ""),
        )
        clips.append(clip_path)

    final_video = WORK_DIR / "short_final.mp4"
    concat_clips(clips, final_video)

    video_id = upload_to_youtube(final_video, script)
    print(f"Uploaded video ID: {video_id} (privacyStatus=private)")


if __name__ == "__main__":
    main()


