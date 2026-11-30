import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import requests

from karma.data_models.dataloader_iterable import DataLoaderIterable
from karma.data_models.model_meta import ModalityType, ModelMeta, ModelType
from karma.models.base_model_abs import BaseModel
from karma.registries.model_registry import register_model_meta
from karma.utils.retry import call_with_retry

logger = logging.getLogger(__name__)

YOOB_API_URL = "https://tts-api.yoob.com/v1/audio/transcriptions"


class YoobAPIError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(f"Yoob API error {status_code}: {message}")
        self.status_code = status_code


class YoobASR(BaseModel):
    """Yoob ASR model for the KARMA framework.

    Sends audio bytes to Yoob's OpenAI-compatible transcription endpoint and returns transcripts.
    Supports yoob-asr-pro-v1 and yoob-asr-turbo-v1. `domain="medical"` turns on Pro's medical vocabulary.
    Auth via YOOB_API_KEY env var or api_key constructor param.
    """

    def __init__(
        self,
        model_name_or_path: str = "yoob-asr-pro-v1",
        api_key: Optional[str] = None,
        api_url: str = YOOB_API_URL,
        language: Optional[str] = None,
        domain: Optional[str] = None,
        timeout: float = 600.0,
        **kwargs,
    ):
        super().__init__(model_name_or_path=model_name_or_path, **kwargs)
        self.model_id = model_name_or_path
        self.api_key = api_key or os.getenv("YOOB_API_KEY")
        if not self.api_key:
            raise ValueError("Yoob API key must be provided as api_key param or YOOB_API_KEY env var")
        self.api_url = api_url
        self.language = language
        self.domain = domain
        self.timeout = timeout
        self.session = None
        self.load_model()

    def load_model(self) -> None:
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {self.api_key}"
        self.is_loaded = True

    def _post(self, audio_bytes: bytes) -> str:
        data = {"model": self.model_id, "response_format": "json"}
        if self.language:
            data["language"] = self.language
        if self.domain:
            data["domain"] = self.domain
        response = self.session.post(
            self.api_url,
            files={"file": ("audio", audio_bytes)},
            data=data,
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise YoobAPIError(response.status_code, response.text[:200])
        return response.json().get("text") or ""

    def transcribe(self, audio_bytes: bytes) -> str:
        try:
            return call_with_retry(lambda: self._post(audio_bytes), description="Yoob transcribe")
        except Exception as e:
            raise RuntimeError(f"Yoob transcription failed: {e}") from e

    def run(self, inputs: List[DataLoaderIterable], max_workers: int = 10, **kwargs):
        if not self.is_loaded:
            self.load_model()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index = {executor.submit(self.transcribe, item.audio): i for i, item in enumerate(inputs)}
            results = [None] * len(inputs)
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    results[idx] = {"text": future.result(), "error": None}
                except Exception as e:
                    logger.warning("Yoob transcription failed for input %d: %s", idx, e)
                    results[idx] = {"text": "", "error": str(e)}

        return results

    def run_with_metadata(self, inputs: List[DataLoaderIterable], **kwargs):
        outputs = self.run(inputs, **kwargs)
        return [
            {
                "text": (out.get("text") or "").strip(),
                "tool_trace": "",
                "error": out.get("error"),
            }
            for out in outputs
        ]

    def preprocess(self, inputs: List[DataLoaderIterable], **kwargs):
        return inputs

    def postprocess(self, outputs: List[str], **kwargs):
        return outputs


YoobASRProV1 = ModelMeta(
    name="yoob-asr-pro-v1",
    description="Yoob-ASR-Pro v1 multilingual speech-to-text model (hosted API)",
    loader_class="karma.models.yoob_asr.YoobASR",
    model_path="yoob-asr-pro-v1",
    loader_kwargs={},
    revision=None,
    reference="https://app.yoob.com/public/docs/speech-to-text",
    model_type=ModelType.AUDIO_RECOGNITION,
    modalities=[ModalityType.AUDIO],
    release_date="2026-11-02",
    version="1",
)

YoobASRProV1Medical = ModelMeta(
    name="yoob-asr-pro-v1-medical",
    description="Yoob-ASR-Pro v1 with domain=medical, tuned for clinical and medical terminology (hosted API)",
    loader_class="karma.models.yoob_asr.YoobASR",
    model_path="yoob-asr-pro-v1",
    loader_kwargs={"domain": "medical"},
    revision=None,
    reference="https://app.yoob.com/public/docs/speech-to-text",
    model_type=ModelType.AUDIO_RECOGNITION,
    modalities=[ModalityType.AUDIO],
    release_date="2026-11-02",
    version="1",
)

YoobASRTurboV1 = ModelMeta(
    name="yoob-asr-turbo-v1",
    description="Yoob-ASR-Turbo v1 fast multilingual speech-to-text model (hosted API)",
    loader_class="karma.models.yoob_asr.YoobASR",
    model_path="yoob-asr-turbo-v1",
    loader_kwargs={},
    revision=None,
    reference="https://app.yoob.com/public/docs/speech-to-text",
    model_type=ModelType.AUDIO_RECOGNITION,
    modalities=[ModalityType.AUDIO],
    release_date="2026-11-02",
    version="1",
)

register_model_meta(YoobASRProV1)
register_model_meta(YoobASRProV1Medical)
register_model_meta(YoobASRTurboV1)
