"""Bengali Food Assistant: Gradio chat.

    python app.py            # then open http://127.0.0.1:7860

Text (Bengali / Banglish / English), voice (Gemini Transcribe) and photos (Gemini vision for now).
Answers always in standard Bengali, from the knowledge base in data/knowledge/.
"""
import logging

import gradio as gr

from food_assistant.chat import Reply, Router, Session

log = logging.getLogger("app")
router = Router()

ERROR_TEXT = "দুঃখিত, এই মুহূর্তে উত্তর দিতে পারছি না (সার্ভার ব্যস্ত)। একটু পরে আবার চেষ্টা করুন।"
QUICK = [("রেসিপি", "get_recipe"), ("উপকরণ", "ingredients"), ("বিকল্প", "substitute"), ("ছবি", "show_image")]
EXAMPLES = ["খিচুড়ির রেসিপি দাও", "alu bhorta 8 joner jonno ki ki lagbe", "biriyani te jafran na thakle ki dibo",
            "tejpata dekhte kemon", "shutki", "luchi kivabe banay"]


def _safe(fn, *args) -> Reply:
    try:
        return fn(*args)
    except Exception as e:                       # API busy / quota / network: keep the chat alive
        log.exception("handler failed")
        return Reply(ERROR_TEXT, "error", debug={"error": f"{type(e).__name__}: {e}"})


def _show(history, reply: Reply):
    """Append the reply (text + photos) and return updates for chat, options, debug."""
    if reply.text:
        history.append({"role": "assistant", "content": reply.text})
    for path in reply.images:
        history.append({"role": "assistant", "content": {"path": path}})
    if reply.options:
        opts = gr.update(choices=[o["name_bn"] for o in reply.options], value=None, visible=True)
    else:
        opts = gr.update(choices=[], value=None, visible=False)
    return history, opts, reply.debug


# ---------------------------------------------------------------- handlers
def on_text(text, history, s):
    text = (text or "").strip()
    if not text:
        return "", history, s, gr.update(), {}
    history = history + [{"role": "user", "content": text}]
    reply = _safe(router.handle, text, s)
    history, opts, debug = _show(history, reply)
    return "", history, s, opts, debug


def on_choice(choice, history, s):
    if not choice or not s.pending:
        return history, s, gr.update(), {}
    names = [o["name_bn"] for o in s.pending["options"]]
    history = history + [{"role": "user", "content": choice}]
    reply = _safe(router.handle, str(names.index(choice) + 1), s)
    history, opts, debug = _show(history, reply)
    return history, s, opts, debug


def on_quick(intent, label, history, s):
    history = history + [{"role": "user", "content": label}]
    reply = _safe(router.handle_intent, intent, s, label)
    history, opts, debug = _show(history, reply)
    return history, s, opts, debug


def on_audio(path, history, s):
    if not path:
        return None, history, s, gr.update(), {}
    try:
        from food_assistant.gemini import transcribe
        text = transcribe(path).strip()
    except Exception as e:
        log.exception("transcribe failed")
        history = history + [{"role": "assistant", "content": ERROR_TEXT}]
        return None, history, s, gr.update(), {"error": f"{type(e).__name__}: {e}"}
    if not text:
        history = history + [{"role": "assistant", "content": "কিছু শুনতে পাইনি, আরেকবার বলুন।"}]
        return None, history, s, gr.update(), {}
    history = history + [{"role": "user", "content": f"🎤 {text}"}]
    reply = _safe(router.handle, text, s)
    history, opts, debug = _show(history, reply)
    debug = {"transcript": text, **debug}
    return None, history, s, opts, debug


def on_image(path, text, history, s):
    if not path:
        return None, text, history, s, gr.update(), {}
    history = history + [{"role": "user", "content": {"path": path}}]
    if text and text.strip():
        history.append({"role": "user", "content": text.strip()})
    reply = _safe(router.handle_image, path, (text or "").strip(), s)
    history, opts, debug = _show(history, reply)
    return None, "", history, s, opts, debug


def on_new():
    return [], Session(), gr.update(choices=[], value=None, visible=False), {}


# ---------------------------------------------------------------- layout
def _chatbot(**kw):
    try:
        return gr.Chatbot(type="messages", **kw)       # Gradio 4/5
    except TypeError:
        return gr.Chatbot(**kw)                        # Gradio 6: messages format is the default


with gr.Blocks(title="বাংলা রান্নার সহকারী") as demo:
    gr.Markdown("## 🍛 বাংলা রান্নার সহকারী\nবাংলা, Banglish বা English-এ লিখুন, বলুন, অথবা খাবারের ছবি দিন। "
                "উত্তর সবসময় বাংলায়।")
    session = gr.State(Session())

    with gr.Row():
        with gr.Column(scale=3):
            chat = _chatbot(height=520, label="কথোপকথন")
            options = gr.Radio(choices=[], label="কোনটা বোঝাচ্ছেন?", visible=False)
            with gr.Row():
                box = gr.Textbox(placeholder="যেমন: খিচুড়ির রেসিপি দাও", show_label=False, scale=5)
                send = gr.Button("পাঠান", variant="primary", scale=1)
            with gr.Row():
                quick = [gr.Button(label, size="sm") for label, _ in QUICK]
                new = gr.Button("নতুন কথোপকথন", size="sm")
            gr.Examples(EXAMPLES, inputs=box, label="উদাহরণ")
        with gr.Column(scale=2):
            audio = gr.Audio(sources=["microphone"], type="filepath", label="🎤 কথা বলুন")
            image = gr.Image(type="filepath", label="📷 খাবার বা মসলার ছবি", height=220)
            with gr.Accordion("ভেতরে কী হচ্ছে (debug)", open=False):
                debug = gr.JSON(label="intent, match, sources")

    text_io = dict(inputs=[box, chat, session], outputs=[box, chat, session, options, debug])
    box.submit(on_text, **text_io)
    send.click(on_text, **text_io)
    options.change(on_choice, [options, chat, session], [chat, session, options, debug])
    for btn, (label, intent) in zip(quick, QUICK):
        btn.click(lambda h, s, i=intent, l=label: on_quick(i, l, h, s), [chat, session],
                  [chat, session, options, debug])
    new.click(on_new, None, [chat, session, options, debug])
    audio.stop_recording(on_audio, [audio, chat, session], [audio, chat, session, options, debug])
    image.upload(on_image, [image, box, chat, session], [image, box, chat, session, options, debug])


if __name__ == "__main__":
    from pathlib import Path
    data = Path(__file__).resolve().parent / "data"
    demo.launch(server_name="127.0.0.1", server_port=7860, allowed_paths=[str(data)])
