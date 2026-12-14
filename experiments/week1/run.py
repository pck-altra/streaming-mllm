"""Run the paired UCF101 pilot locally. Python, OpenCV and llama.cpp are bundled."""
import base64
import csv
import json
import math
import re
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
MODEL = "SmolVLM2-500M-Video-Instruct-Q8_0.gguf"
PROJECTOR = "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf"


def evaluate(url, item, hz):
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(ROOT / "data" / item["video"]))
    fps = cap.get(cv2.CAP_PROP_FPS)
    assert fps > 0
    deadline = float(item["query_s"])
    indices = [math.floor(k * fps / hz) for k in range(math.floor(deadline * hz) + 1)]
    images = []
    targets = set(indices)
    try:
        for idx in range(indices[-1] + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {idx} in {item['video']}")
            if idx in targets:
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                assert ok
                encoded = base64.b64encode(jpg).decode("ascii")
                images.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}})
    finally:
        cap.release()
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
    assert max(timestamps) <= deadline and len(indices) == len(images)
    return {**item, "hz": hz, "fps": fps, "frame_count": len(indices),
            "indices": json.dumps(indices), "timestamps_s": json.dumps([round(t, 4) for t in timestamps]),
            "evidence_hit": int(any(float(item["evidence_start_s"]) <= t <=
                                    float(item["evidence_end_s"]) for t in timestamps)),
            "raw_answer": raw, "predicted": letter, "correct": int(letter == item["gold"]),
            "end_to_end_s": round(elapsed, 4)}


def main():
    with (ROOT / "questions.csv").open(encoding="utf-8-sig") as f:
        items = list(csv.DictReader(f))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [ROOT / "runtime/llama/llama-server.exe", "-m", ROOT / "model" / MODEL,
            "--mmproj", ROOT / "model" / PROJECTOR, "--alias", "local-video",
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
            for hz in (1, 4):
                evaluate(url, items[0], hz)
            for i, item in enumerate(items):
                for hz in ((4, 1) if i % 2 == 0 else (1, 4)):
                    row = evaluate(url, item, hz)
                    rows.append(row)
                    print(item["video"], hz, row["raw_answer"], row["end_to_end_s"], flush=True)
        finally:
            server.terminate()
            server.wait()
    tmp = ROOT / "predictions.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(ROOT / "predictions.csv")
    for hz in (4, 1):
        group = [r for r in rows if r["hz"] == hz]
        print(hz, "Hz:", sum(r["correct"] for r in group), "/", len(group),
              "median seconds:", statistics.median(r["end_to_end_s"] for r in group))


if __name__ == "__main__":
    main()
