"""Compare three equal-budget frame selectors using the adjacent week1 deployment."""
import base64
import csv
import json
import math
import re
import socket
import numpy as np
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "week1"
METHODS = ("uniform", "difference", "review")
MODEL = "SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
PROJECTOR = "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf"


def select_frames(item, method):
    cap = cv2.VideoCapture(str(ROOT / "data" / item["video"]))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert fps > 0
    deadline = float(item["query_s"])
    pool = [math.floor(k * fps / 4) for k in range(math.floor(deadline * 4) + 1)]
    targets = set(pool)
    frames = []
    scores = []
    previous = None
    try:
        for idx in range(pool[-1] + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {idx}")
            if idx in targets:
                frames.append(frame)
                if method == "difference":
                    small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    scores.append(0 if previous is None else cv2.absdiff(gray, previous).mean())
                    previous = gray
    finally:
        cap.release()
    bins = np.array_split(np.arange(len(pool)), 2)
    if method == "uniform":
        slots = [int(part[(len(part)-1)//2]) for part in bins]
    elif method == "difference":
        slots = [int(max(part, key=lambda k: scores[k])) for part in bins]
    else:
        slots = json.loads(item["review_slots"])
    assert slots == sorted(set(slots)) and len(slots) == 2
    return slots, [pool[k] for k in slots], [frames[k] for k in slots], fps


def evaluate(url, item, method):
    start = time.perf_counter()
    slots, indices, frames, fps = select_frames(item, method)
    images = []
    for frame in frames:
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        encoded = base64.b64encode(jpg).decode("ascii")
        images.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}})
    prompt = (f"These are consecutive sampled frames in chronological order. {item['question']} "
              f"A: {item['option_a']}. B: {item['option_b']}. Answer with only A or B.")
    payload = {"model": "local-video", "messages": [{"role": "user", "content": images + [
        {"type": "text", "text": prompt}]}], "temperature": 0, "seed": 42,
        "max_tokens": 8, "cache_prompt": False}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()) from exc
    elapsed = time.perf_counter() - start
    raw = result["choices"][0]["message"]["content"].strip()
    match = re.match(r"^\s*([AB])(?:\b|[.):])", raw, re.I)
    letter = match.group(1).upper() if match else ""
    timestamps = [i/fps for i in indices]
    assert max(timestamps) <= float(item["query_s"]) and len(indices) == len(images) == 2
    stages = json.loads(item["evidence_slots"])
    hits = sum(bool(set(stage).intersection(slots)) for stage in stages)
    return {**item, "method": method, "fps": fps, "frame_count": len(indices),
            "slots": json.dumps(slots), "indices": json.dumps(indices),
            "timestamps_s": json.dumps([round(t, 4) for t in timestamps]),
            "stages_hit": hits, "stage_count": len(stages), "full_evidence": int(hits == len(stages)),
            "raw_answer": raw, "predicted": letter, "correct": int(letter == item["gold"]),
            "end_to_end_s": round(elapsed, 4)}


def main():
    with (ROOT / "annotations.csv").open(encoding="utf-8-sig") as f:
        items = list(csv.DictReader(f))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [BASE / "runtime/llama/llama-server.exe", "-m", BASE / "model" / MODEL,
            "--mmproj", BASE / "model" / PROJECTOR, "--alias", "local-video",
            "--device", "Vulkan0", "-ngl", "99", "-c", "8192", "-np", "1",
            "--no-cache-prompt", "--offline", "--host", "127.0.0.1", "--port", str(port)]
    rows = []
    with (ROOT / "server.log").open("w", encoding="utf-8") as log:
        server = subprocess.Popen(args, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("Server exited; see server.log")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server startup timed out")
            for method in METHODS:
                evaluate(url, items[0], method)
            for i, item in enumerate(items):
                offset = i % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    rows.append(evaluate(url, item, method))
                print(i+1, item["video"], flush=True)
        finally:
            server.terminate()
            server.wait()
    tmp = ROOT / "predictions.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(ROOT / "predictions.csv")
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        print(method, len(group), "correct", sum(r["correct"] for r in group),
              "evidence", sum(r["full_evidence"] for r in group))


if __name__ == "__main__":
    main()
