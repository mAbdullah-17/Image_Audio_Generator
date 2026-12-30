import base64, io, json, os, time, uuid
from pathlib import Path
import requests
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
HISTORY = DATA / "chats.json"
ICON, LOGO = str(ROOT / "assets/icon.svg"), str(ROOT / "assets/logo.svg")
st.set_page_config(page_title="NEXORA AI", page_icon=ICON, layout="wide")

def env(key, default=""):
    return os.getenv(key, "").strip() or default

def ready(model):
    return all(env(k) for k in ("AI_API_KEY", "AI_BASE_URL", model))

def call(model, path_key, path, **kw):
    if not ready(model):
        raise RuntimeError(f"Set AI_API_KEY, AI_BASE_URL and {model} in .env, then restart.")
    r = requests.post(env("AI_BASE_URL").rstrip("/") + env(path_key, path),
                      headers={"Authorization": f"Bearer {env('AI_API_KEY')}"}, timeout=180, **kw)
    if not r.ok:
        raise RuntimeError(f"Provider returned {r.status_code}: {r.text[:300]}")
    return r

def stream_chat(history, reply):
    messages = [{"role": m["role"], "content": m["content"]} for m in history if m["content"]]
    r = call("CHAT_MODEL", "CHAT_PATH", "/chat/completions", stream=True,
             json={"model": env("CHAT_MODEL"), "messages": messages, "stream": True})
    if "application/json" in r.headers.get("content-type", ""):
        reply["content"] = r.json()["choices"][0]["message"]["content"]
        yield reply["content"]
        return
    for line in r.iter_lines():
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        choices = json.loads(data).get("choices") or [{}]
        part = choices[0].get("delta", {}).get("content") or ""
        reply["content"] += part
        yield part

def find_link(data, keys):
    for box in (data, data.get("result"), data.get("output")):
        if isinstance(box, dict):
            for key in keys:
                if box.get(key):
                    return box[key]

def wait_for_job(job, keys):
    headers = {"Authorization": f"Bearer {env('AI_API_KEY')}"}
    base = env("AI_BASE_URL").rstrip("/")
    urls = [f"{base}/status/{job['job_id']}/"]
    if job.get("poll_url"):
        urls += [requests.compat.urljoin(base, job["poll_url"]),
                 requests.compat.urljoin("https://free.ai", job["poll_url"])]
    deadline = time.time() + 300
    last = "no reply"
    while time.time() < deadline:
        for url in urls:
            r = requests.get(url, headers=headers, timeout=30)
            last = f"{r.status_code} from {url}: {r.text[:300]}"
            if r.ok and "json" in r.headers.get("content-type", ""):
                data = r.json()
                if find_link(data, keys):
                    return data
                if str(data.get("status", "")).lower() in ("failed", "error", "cancelled"):
                    raise RuntimeError(f"The queued job failed: {r.text[:300]}")
                break
        time.sleep(3)
    raise RuntimeError(f"Timed out waiting for the job. Last reply: {last}")

def fetch_output(response, *keys):
    data = response.json()
    if not find_link(data, keys) and data.get("job_id"):
        data = wait_for_job(data, keys)
    link = find_link(data, keys)
    if not link:
        raise RuntimeError(f"No file link in the provider's reply: {str(data)[:300]}")
    got = requests.get(requests.compat.urljoin(env("AI_BASE_URL"), link), timeout=120)
    got.raise_for_status()
    return got

def make_image(prompt, style="", preset="square"):
    sizes = {"square": "1024x1024", "portrait": "1024x1536", "landscape": "1536x1024"}
    width, height = env(f"SIZE_{preset.upper()}", sizes[preset]).split("x")
    r = call("IMAGE_MODEL", "IMAGE_PATH", "/image/generate/",
             json={"model": env("IMAGE_MODEL"), "width": int(width), "height": int(height),
                   "prompt": f"{prompt}. Style: {style}" if style else prompt})
    raw = fetch_output(r, "image_url", "output_url").content
    path = DATA / f"{time.time_ns()}.png"
    path.write_bytes(raw)
    path.with_suffix(".txt").write_text(prompt, encoding="utf-8")
    return path

def speech(text):
    r = call("TTS_MODEL", "TTS_PATH", "/tts/",
             json={"model": env("TTS_MODEL"), "text": text[:4000], "format": "mp3",
                   "voice": env("TTS_VOICE", "af_heart")})
    return fetch_output(r, "audio_url", "output_url").content, "audio/mpeg"

def transcribe(audio):
    r = call("STT_MODEL", "STT_PATH", "/stt/", data={"model": env("STT_MODEL")},
             files={"file": ("speech.wav", audio.getvalue(), "audio/wav")})
    return r.json()["text"]

state = st.session_state
if "chats" not in state:
    try:
        state.chats = json.loads(HISTORY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state.chats = {}
state.setdefault("page", "Dashboard")
state.setdefault("cid", None)

def save():
    HISTORY.write_text(json.dumps(state.chats), encoding="utf-8")

def go(page, cid="keep"):
    state.page = page
    if cid != "keep":
        state.cid = cid

def delete(cid):
    state.chats.pop(cid, None)
    if state.cid == cid:
        state.cid = None
    save()

def chat_list(items):
    if not items:
        st.caption("No conversations to show.")
    for cid, chat in items:
        a, b = st.columns([8, 1])
        a.button(chat["title"], key=f"o{cid}", on_click=go, args=("AI Chat", cid), width="stretch")
        b.button("", key=f"d{cid}", icon=":material/delete:", on_click=delete, args=(cid,), help="Delete")

def gallery(limit=None):
    files = sorted(DATA.glob("*.png"), reverse=True)[:limit]
    if not files:
        st.caption("No images yet.")
    cols = st.columns(4)
    for i, path in enumerate(files):
        with cols[i % 4]:
            note = path.with_suffix(".txt")
            st.image(str(path), caption=note.read_text(encoding="utf-8")[:80] if note.exists() else None)
            st.download_button("Download", path.read_bytes(), path.name, "image/png", key=f"g{path.name}")

st.logo(LOGO, icon_image=ICON, size="large")
with st.sidebar:
    st.caption("One AI. Multiple Possibilities.")
    st.button("New Chat", type="primary", on_click=go, args=("AI Chat", None), width="stretch")
    st.radio("Navigation", ["Dashboard", "AI Chat", "Image Studio", "Voice Studio", "Chat History", "Settings"],
             key="page", label_visibility="collapsed")
    st.text_input("Your name", key="name")

page = state.page
st.title(page)
try:
    if page == "Dashboard":
        st.subheader(f"Welcome, {state.name}" if state.get("name") else "Welcome")
        st.button("Start a conversation", type="primary", on_click=go, args=("AI Chat", None))
        cards = [("AI Chat", "Ask questions and receive intelligent responses.", ":material/chat:"),
                 ("Image Studio", "Transform your ideas into AI-generated images.", ":material/image:"),
                 ("Voice Studio", "Talk to AI and generate natural-sounding speech.", ":material/graphic_eq:")]
        for col, (name, text, icon) in zip(st.columns(3), cards):
            with col.container(border=True):
                st.write(text)
                st.button(name, icon=icon, on_click=go, args=(name,), width="stretch")
        st.subheader("Recent conversations")
        chat_list(list(state.chats.items())[::-1][:4])
        st.subheader("Recent images")
        gallery(4)

    elif page == "AI Chat":
        chat = state.chats.get(state.cid)
        messages = chat["messages"] if chat else []
        for i, m in enumerate(messages):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("image") and Path(m["image"]).exists():
                    st.image(m["image"])
                if m["role"] == "assistant" and m["content"]:
                    with st.expander("Copy"):
                        st.code(m["content"], language=None, wrap_lines=True)
                    if st.button("Read aloud", key=f"s{i}"):
                        audio, mime = speech(m["content"])
                        st.audio(audio, format=mime, autoplay=True)
        regenerate = messages and st.button("Regenerate", icon=":material/refresh:")
        as_image = st.toggle("Create an image")
        heard = None
        if ready("STT_MODEL"):
            audio = st.audio_input("Record a message")
            if audio and st.button("Send recording"):
                heard = transcribe(audio)
        prompt = st.chat_input("Message NEXORA AI") or heard
        if regenerate:
            while messages and messages[-1]["role"] == "assistant":
                messages.pop()
            as_image = messages[-1].get("as_image", False)
        elif prompt:
            if not chat:
                state.cid = uuid.uuid4().hex
                chat = state.chats[state.cid] = {"title": prompt[:48], "messages": []}
                messages = chat["messages"]
            messages.append({"role": "user", "content": prompt, "as_image": as_image})
            with st.chat_message("user"):
                st.markdown(prompt)
        if prompt or regenerate:
            reply = {"role": "assistant", "content": ""}
            history = list(messages)
            messages.append(reply)
            st.button("Stop generating")
            try:
                with st.chat_message("assistant"), st.spinner("Generating..."):
                    if as_image:
                        reply["image"] = str(make_image(history[-1]["content"]))
                        reply["content"] = "Here is your image."
                    else:
                        st.write_stream(stream_chat(history, reply))
            except Exception:
                reply["content"] = reply["content"] or "No response. Use Regenerate to retry."
                save()
                raise
            finally:
                save()
            st.rerun()

    elif page == "Image Studio":
        left, right = st.columns([1, 2])
        with left:
            prompt = st.text_area("Image prompt")
            style = st.selectbox("Style", ["", "Photorealistic", "Digital art", "Watercolor", "3D render", "Line art"],
                                 format_func=lambda s: s or "No style")
            presets = {"square": "1:1 Square (1024 x 1024)", "portrait": "2:3 Portrait (1024 x 1536)",
                       "landscape": "3:2 Landscape (1536 x 1024)"}
            preset = st.selectbox("Aspect ratio", list(presets), format_func=presets.get)
            run = st.button("Generate image", type="primary", disabled=not prompt.strip())
        with right:
            if run:
                with st.spinner("Generating your image..."):
                    state.image = str(make_image(prompt, style, preset))
            if state.get("image"):
                st.image(state.image)
                st.download_button("Download image", Path(state.image).read_bytes(), "nexora.png", "image/png")
            else:
                st.info("Your preview will appear here.")
        st.subheader("History")
        gallery()

    elif page == "Voice Studio":
        audio = st.audio_input("Record your voice")
        if audio and st.button("Transcribe"):
            state.voice_text = transcribe(audio)
        text = st.text_area("Text to speak", key="voice_text", max_chars=4000)
        if st.button("Generate speech", type="primary", disabled=not text.strip()):
            data, mime = speech(text)
            st.audio(data, format=mime)
            st.download_button("Download audio", data, "nexora-speech", mime)

    elif page == "Chat History":
        query = st.text_input("Search chats").lower()
        chat_list([(c, v) for c, v in list(state.chats.items())[::-1]
                   if query in (v["title"] + " ".join(m["content"] for m in v["messages"])).lower()])

    else:
        for key, label in [("CHAT", "Chat"), ("IMAGE", "Images"), ("TTS", "Speech output"), ("STT", "Speech input")]:
            st.write(f"{label}: {'configured' if ready(key + '_MODEL') else 'not configured'}")
        st.caption("Set keys and models in .env. Switch light or dark theme from the top-right menu, under Settings.")
except (RuntimeError, requests.RequestException, KeyError, ValueError) as error:
    st.error(str(error))
