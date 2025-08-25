from dataclasses import dataclass
import io
import json
import urllib.request
import time

from typing import Callable, Optional

@dataclass
class GenerationResponse:
    thinking_tokens:int = 0
    response_tokens:int = 0
    duration_seconds:float = 0.0
    text:str = ""

class OllamaClient:

    STATUS_THINKING = "Thinking..."
    STATUS_RESPONDING = "Responding..."

    @dataclass
    class _GenerateRequest:
        model:str
        prompt:str

        def __init__(self, model: str, prompt: str):
            self.model = model
            self.prompt = prompt

    @dataclass
    class _GenerateResponse:
        model:str
        created_at:str
        response:str
        thinking:str
        done:bool

        def __init__(self, data):
            self.model = data.get("model", "")
            self.created_at = data.get("created_at", "")
            self.response = data.get("response", "")
            self.thinking = data.get("thinking", "")
            self.done = data.get("done", False)

        def __str__(self) -> str:
            if self.thinking:
                return self.thinking
            if self.response:
                return self.response
            return ""

    def __init__(self, model_name: str = "gpt-oss:20b", base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.generate_url = f"{self.base_url}/api/generate"
        self.model_name = model_name

    def generate(self, prompt: str, status_callback: Optional[Callable[[str], None]] = None) -> GenerationResponse:
        gen_request = self._GenerateRequest(model=self.model_name, prompt=prompt)
        gen_request_json = json.dumps(gen_request.__dict__)

        http_req = urllib.request.Request(self.generate_url, 
            data=gen_request_json.encode("utf-8"),
            headers={"Content-Type": "application/json"})
        
        response = GenerationResponse()
        last_state = ""
        started_at = time.time()

        with urllib.request.urlopen(http_req) as resp:
            text_stream = io.TextIOWrapper(resp, encoding="utf-8", newline=None)

            # Read the response line by line
            for line in text_stream:
                state = ""
                resp = self._GenerateResponse(json.loads(line))

                if resp.thinking:
                    response.thinking_tokens += 1
                    state = self.STATUS_THINKING

                if resp.response:
                    response.response_tokens += 1
                    response.text += resp.response
                    state = self.STATUS_RESPONDING

                if last_state != state and status_callback:
                    status_callback(state)
                    last_state = state

                if resp.done:
                    response.duration_seconds = time.time() - started_at
                    break

        return response
