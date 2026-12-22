"""Exercise different prompt lengths, some crossing a 256-token page boundary."""

import concurrent.futures
import json
import os
import time
import urllib.request

url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:18193/v1")
samples = [
    ("用中文详细介绍北京的旅游景点。", 72),
    ("请只回答中国的首都。", 8),
    ("The following text is unrelated. " * 58 + "What is the capital of France?", 24),
    ("用中文写一首关于海洋的诗。", 32),
    ("Repeat exactly the word banana.", 12),
    ("用中文解释地球的自转。", 16),
    ("List three planets in the solar system.", 18),
]


def request(i):
    prompt, limit = samples[i]
    payload = dict(
        model="minicpm5.16a3.v0314",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=limit,
        chat_template_kwargs={"enable_thinking": False},
    )
    req = urllib.request.Request(
        url + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer local-only",
        },
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=240) as response:
        result = json.load(response)
    end = time.monotonic()
    c = result["choices"][0]
    assert result["usage"]["completion_tokens"] > 0 and c["finish_reason"] in (
        "stop",
        "length",
    )
    return start, end, c["message"], result["usage"]["completion_tokens"]


if __name__ == "__main__":
    reference = [request(i) for i in range(len(samples))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        future = [pool.submit(request, 0)]
        time.sleep(0.5)
        future.extend(pool.submit(request, i) for i in range(1, len(samples)))
        batch = [f.result() for f in future]
    for i, (a, b) in enumerate(zip(reference, batch)):
        common = 0
        for s, t in zip(str(a[2]), str(b[2])):
            if s != t:
                break
            common += 1
        print(
            i,
            "tokens",
            a[3],
            b[3],
            "exact",
            a[2] == b[2],
            "common chars",
            common,
            "time",
            round(b[0] - batch[0][0], 3),
            round(b[1] - batch[0][0], 3),
        )
    assert batch[4][0] < batch[0][1]
    assert all(a[2] == b[2] for a, b in zip(reference, batch)), (
        "Batch output differs; inspect before proceeding"
    )
