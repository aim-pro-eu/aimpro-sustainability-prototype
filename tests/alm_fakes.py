"""A fake server context and upstream for the ALM tests: no Ollama, no OpenRouter, no power counters."""
import json
import os
import shutil
import sys
import tempfile
import threading
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import alm_gateway as AG  # noqa: E402

HEADERS = {"X-ALM-Run": "run-1", "X-ALM-Request": "req-1", "X-ALM-Context": "ctx-1", "X-ALM-Mode": "LEARNING",
           "X-ALM-Agent": "lesson-explainer"}


class FakeMeter:
    available = True

    def __init__(self, wh):
        self.wh = wh

    def start(self):
        return {}

    def stop(self, run):
        return {"wh": self.wh, "confidence": "MEASURED", "durationS": 2.0, "source": "fake meter", "scope": "test",
                "baselineSubtracted": True}


class FakeCtx:
    OLLAMA = "http://127.0.0.1:11434"

    def __init__(self, wh=0.5):
        self.METER = FakeMeter(wh)
        self.GEN_LOCK = threading.Lock()

    def model_profiles(self):
        return [{"name": "qwen3.8:latest", "parameterSize": "27.3B", "paramsB": 27.3, "sizeClass": "large", "installed": True,
                 "inferenceMode": "STREAMING", "baselineWhPerToken": 0.0005},
                {"name": "gemma3:4b", "parameterSize": "4.3B", "paramsB": 4.3, "sizeClass": "small", "installed": True,
                 "inferenceMode": "STREAMING", "baselineWhPerToken": 0.00016}]

    def device_context(self, zone):
        return {"type": "DeviceContext", "id": "DeviceContext_0", "deviceType": "laptop", "cpuClass": "test", "zone": zone,
                "instruments": ["MI-IOREPORT", "MI-ESTIMATE-MODEL"]}

    def now(self):
        return datetime.now().isoformat(timespec="seconds")

    @staticmethod
    def load(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)


def reply(content="ok", prompt=100, completion=200):
    return {"id": "chatcmpl-test", "object": "chat.completion", "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}}


def use_fakes(test, wh=0.5):
    """Points alm_gateway at a fake context, a temporary data directory and a fake upstream; restored after the test."""
    saved = {k: getattr(AG, k) for k in ("ctx", "DIR", "_post", "require_local", "openrouter_token")}
    tmp = tempfile.mkdtemp()
    fake = FakeCtx(wh)
    test.posted = []

    def post(url, body, headers, timeout=900):
        test.posted.append((url, body, headers))
        return reply()
    AG.ctx, AG.DIR, AG._post = fake, tmp, post
    AG.require_local = lambda name: None
    AG.openrouter_token = lambda: "test-token"

    def restore():
        for k, v in saved.items():
            setattr(AG, k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    test.addCleanup(restore)
    return fake
