import base64, io, json, sys, urllib.request
from PIL import Image, ImageDraw, ImageFont
port, out = sys.argv[1], sys.argv[2]
def font(size):
    return ImageFont.load_default(size=size)
def card():
    im = Image.new("RGB", (896, 896), "white"); d = ImageDraw.Draw(im)
    d.text((40, 40), "MYRON 4821", fill="black", font=font(120))
    d.text((40, 220), "left to right", fill="black", font=font(64))
    d.rectangle((60, 600, 300, 840), fill=(0, 60, 220))
    d.ellipse((600, 600, 840, 840), fill=(220, 20, 20))
    d.polygon([(700, 330), (840, 560), (560, 560)], fill=(20, 160, 40))
    return im
def wide():
    im = Image.new("RGB", (1344, 448), "white"); d = ImageDraw.Draw(im)
    for i, (name, col) in enumerate([("ONE", (220, 20, 20)), ("TWO", (20, 160, 40)), ("THREE", (0, 60, 220)), ("FOUR", (230, 150, 0))]):
        d.rectangle((i * 336 + 20, 40, i * 336 + 316, 408), outline=col, width=14)
        d.text((i * 336 + 60, 170), name, fill="black", font=font(80))
    return im
def tall():
    im = Image.new("RGB", (448, 1344), "white"); d = ImageDraw.Draw(im)
    for i, name in enumerate(["ALPHA", "BRAVO", "CHARLIE", "DELTA"]):
        d.text((40, i * 336 + 110), name, fill="black", font=font(84))
    return im
cases = [
    ("card", card(), "Read every piece of text in the image exactly. Then name the shape and its color in the bottom-left corner, in the bottom-right corner, and the shape above the bottom-right one."),
    ("wide", wide(), "The image has four boxes in a row. List the word in each box from left to right, with the color of its box border."),
    ("tall", tall(), "List the words in the image from top to bottom."),
]
res = {}
for name, im, q in cases:
    buf = io.BytesIO(); im.save(buf, "PNG"); im.save(f"{out}-{name}.png")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    payload = {"model": "glimmer15", "max_tokens": 400, "temperature": 0.0,
               "chat_template_kwargs": {"reasoning_effort": "low"},
               "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": q}]}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            body = json.load(r)
        res[name] = {"answer": body["choices"][0]["message"].get("content"), "usage": body.get("usage")}
    except Exception as e:
        res[name] = {"error": repr(e), "body": getattr(e, "read", lambda: b"")()[:600].decode("utf-8", "replace") if hasattr(e, "read") else ""}
    print(name, "=>", json.dumps(res[name])[:900], flush=True)
json.dump(res, open(out + ".json", "w"), indent=1)
