"""Stateless HTTP runtime for caption-conditioned Japanese speech synthesis.

The public API intentionally has no reference-audio, reference-latent, upload,
or speaker-cloning input. Voice profiles are plain JSON settings held by the
client. Generated files live only in a temporary job directory.
"""

from __future__ import annotations

import base64
import io
import os
import re
import shutil
import signal
import tempfile
import threading
import time
import uuid
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field, field_validator

from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    save_wav,
)


MODEL_REPO = os.getenv(
    "IRODORI_MODEL_REPO", "Aratako/Irodori-TTS-600M-v3-VoiceDesign"
)
MODEL_REV = os.getenv(
    "IRODORI_MODEL_REV", "e863a3a93e652e09afeff3e84823a206a0a60314"
)
CODE_REV = os.getenv(
    "IRODORI_CODE_REV", "eaf74d6a19138f743acb5b71a445fd25a57db987"
)
CODEC_REPO = os.getenv(
    "IRODORI_CODEC_REPO", "Aratako/Semantic-DACVAE-Japanese-32dim"
)
CODEC_REV = os.getenv(
    "IRODORI_CODEC_REV", "47376ee24834d7a05a48ebabfe3cde29b3c5e214"
)
JOB_TTL_SECONDS = int(os.getenv("RUNTIME_JOB_TTL_SECONDS", "1800"))
MAX_BATCH_LINES = 500
WORK_ROOT = Path(tempfile.mkdtemp(prefix="speech-runtime-"))
SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


class VoiceSettings(BaseModel):
    numSteps: int = Field(default=32, ge=8, le=80)
    cfgScaleText: float = Field(default=3.0, ge=0.0, le=12.0)
    cfgScaleCaption: float = Field(default=3.0, ge=0.0, le=12.0)
    durationScale: float = Field(default=1.0, ge=0.5, le=2.0)


class VoiceRequest(BaseModel):
    description: str = Field(min_length=1, max_length=1000)
    seed: int = Field(ge=0, le=2**63 - 1)
    sampleText: str = Field(default="この声で音声を生成します。", min_length=1, max_length=500)
    settings: VoiceSettings = Field(default_factory=VoiceSettings)

    @field_validator("description", "sampleText")
    @classmethod
    def non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class GenerateLine(BaseModel):
    id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    text: str = Field(min_length=1, max_length=1000)
    caption: str = Field(min_length=1, max_length=1000)
    seed: int = Field(ge=0, le=2**63 - 1)
    fileName: str = Field(min_length=1, max_length=128)
    settings: VoiceSettings = Field(default_factory=VoiceSettings)

    @field_validator("text", "caption", "fileName")
    @classmethod
    def non_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class GenerateRequest(BaseModel):
    modelSha: str = Field(min_length=40, max_length=64)
    codeSha: str = Field(min_length=40, max_length=64)
    codecSha: str = Field(min_length=40, max_length=64)
    lines: list[GenerateLine] = Field(min_length=1, max_length=MAX_BATCH_LINES)

    @field_validator("lines")
    @classmethod
    def unique_ids(cls, value: list[GenerateLine]) -> list[GenerateLine]:
        ids = [line.id for line in value]
        if len(ids) != len(set(ids)):
            raise ValueError("line ids must be unique")
        return value


@dataclass
class LineState:
    id: str
    file_name: str
    status: str = "wait"
    duration: float | None = None
    error: str | None = None
    path: Path | None = None
    ogg_path: Path | None = None

    def public(self) -> dict:
        result: dict = {"id": self.id, "status": self.status}
        if self.duration is not None:
            result["duration"] = self.duration
        if self.error is not None:
            result["error"] = self.error
        return result


@dataclass
class Job:
    id: str
    root: Path
    lines: dict[str, LineState]
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def public(self) -> dict:
        return {
            "jobId": self.id,
            "status": self.status,
            "lines": [line.public() for line in self.lines.values()],
        }


app = FastAPI(title="Speech Runtime", version="1.0.0", docs_url=None, redoc_url=None)
runtime: InferenceRuntime | None = None
runtime_error: str | None = None
jobs: dict[str, Job] = {}
jobs_lock = threading.Lock()


def _cleanup_expired() -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    with jobs_lock:
        expired = [job_id for job_id, job in jobs.items() if job.updated_at < cutoff]
        for job_id in expired:
            job = jobs.pop(job_id)
            shutil.rmtree(job.root, ignore_errors=True)


def _runtime() -> InferenceRuntime:
    if runtime is None:
        detail = runtime_error or "model is still loading"
        raise HTTPException(status_code=503, detail=detail)
    return runtime


def _wav_bytes(audio: torch.Tensor, sample_rate: int) -> bytes:
    audio_cpu = audio.detach().to(device="cpu", dtype=torch.float32)
    samples = audio_cpu.squeeze(0).clamp(-1, 1).mul(32767).to(torch.int16)
    if samples.ndim == 2:
        channels = int(samples.shape[0])
        frames = samples.transpose(0, 1).contiguous().numpy().tobytes()
    else:
        channels = 1
        frames = samples.numpy().tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames)
    return buffer.getvalue()



def save_ogg(path: Path, audio: torch.Tensor, sample_rate: int) -> None:
    """wav と併せて Ogg Vorbis を書く。

    RPGツクールなど ogg しか受け付けない環境があるため、生成時に両方を作る。
    エンコードは soundfile（libsndfile / BSD）が行う。ffmpeg は
    GPL/LGPL の配布条件が製品に及ぶため使わない。
    """
    samples = audio.detach().to(torch.float32).cpu().numpy()
    if samples.ndim > 1:
        samples = samples.squeeze()
    sf.write(str(path), samples, sample_rate, format="OGG", subtype="VORBIS")


def _sample(text: str, caption: str, seed: int, settings: VoiceSettings):
    return _runtime().synthesize(
        SamplingRequest(
            text=text,
            caption=caption,
            no_ref=True,
            seed=seed,
            num_steps=settings.numSteps,
            cfg_scale_text=settings.cfgScaleText,
            cfg_scale_caption=settings.cfgScaleCaption,
            cfg_scale_speaker=0.0,
            duration_scale=settings.durationScale,
            decode_mode="sequential",
            num_candidates=1,
        )
    )


def _profile(request: VoiceRequest) -> dict:
    return {
        "description": request.description,
        "seed": request.seed,
        "modelRepo": MODEL_REPO,
        "modelSha": MODEL_REV,
        "codeSha": CODE_REV,
        "codecSha": CODEC_REV,
        "settings": request.settings.model_dump(),
    }


def _run_job(job: Job, request: GenerateRequest) -> None:
    job.status = "running"
    try:
        for item in request.lines:
            state = job.lines[item.id]
            state.status = "run"
            job.updated_at = time.time()
            try:
                result = _sample(item.text, item.caption, item.seed, item.settings)
                filename = SAFE_NAME.sub("_", item.fileName).strip("._") or item.id
                path = job.root / f"{filename}__{item.id}.wav"
                save_wav(path, result.audio, result.sample_rate)
                state.path = path
                # ogg が作れなくても wav は使えるので、失敗しても行は完了扱いにする
                try:
                    ogg_path = path.with_suffix(".ogg")
                    save_ogg(ogg_path, result.audio, result.sample_rate)
                    state.ogg_path = ogg_path
                except Exception:
                    state.ogg_path = None
                state.duration = float(result.audio.shape[-1]) / float(result.sample_rate)
                state.status = "done"
            except Exception as exc:  # keep the rest of a large batch resumable
                state.status = "err"
                state.error = str(exc)[:500]
            job.updated_at = time.time()

        done_count = sum(line.status == "done" for line in job.lines.values())
        if done_count == len(job.lines):
            job.status = "done"
        elif done_count > 0:
            job.status = "partial"
        else:
            job.status = "failed"
    finally:
        job.updated_at = time.time()


@app.on_event("startup")
def load_model() -> None:
    global runtime, runtime_error
    try:
        checkpoint = hf_hub_download(
            repo_id=MODEL_REPO,
            filename="model.safetensors",
            revision=MODEL_REV,
        )
        codec_path = hf_hub_download(
            repo_id=CODEC_REPO,
            filename="weights.pth",
            revision=CODEC_REV,
        )
        runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=checkpoint,
                model_device="cuda",
                # T4 is common on free Colab and has no native BF16 path.
                model_precision="fp32",
                codec_repo=codec_path,
                codec_device="cuda",
                codec_precision="fp32",
                codec_deterministic_encode=True,
                codec_deterministic_decode=True,
            )
        )
    except Exception as exc:
        runtime_error = str(exc)


@app.get("/")
@app.get("/health")
def health() -> dict:
    _cleanup_expired()
    return {
        "ok": runtime is not None,
        "ready": runtime is not None,
        "modelRepo": MODEL_REPO,
        "modelSha": MODEL_REV,
        "codeSha": CODE_REV,
        "codecSha": CODEC_REV,
        "detail": runtime_error,
    }


@app.post("/voice/design")
def design_voice(request: VoiceRequest) -> dict:
    result = _sample(request.sampleText, request.description, request.seed, request.settings)
    payload = _profile(request)
    payload.update(
        {
            "sampleRate": result.sample_rate,
            "audioBase64": base64.b64encode(
                _wav_bytes(result.audio, result.sample_rate)
            ).decode("ascii"),
        }
    )
    return payload


@app.post("/voice/freeze")
def freeze_voice(request: VoiceRequest) -> dict:
    _runtime()
    return _profile(request)


@app.post("/generate", status_code=202)
def generate(request: GenerateRequest) -> dict:
    _runtime()
    if (
        request.modelSha != MODEL_REV
        or request.codeSha != CODE_REV
        or request.codecSha != CODEC_REV
    ):
        raise HTTPException(
            status_code=409,
            detail="voice profile was created with a different model or runtime revision",
        )
    _cleanup_expired()
    job_id = uuid.uuid4().hex
    root = WORK_ROOT / job_id
    root.mkdir(parents=True, exist_ok=False)
    job = Job(
        id=job_id,
        root=root,
        lines={item.id: LineState(item.id, item.fileName) for item in request.lines},
    )
    with jobs_lock:
        jobs[job_id] = job
    threading.Thread(target=_run_job, args=(job, request), daemon=True).start()
    return job.public()


def _job(job_id: str) -> Job:
    with jobs_lock:
        job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found or expired")
    return job


@app.get("/generate/{job_id}")
def generation_status(job_id: str) -> dict:
    return _job(job_id).public()


@app.post("/shutdown")
def shutdown() -> dict:
    """ランタイムを止める。

    利用者が明示的に終了したときだけ呼ばれる。先に応答を返してから
    自分に SIGTERM を送る。そうしないとアプリ側が「終了したのか
    落ちたのか」を区別できない。トンネルと Colab ランタイムの解放は
    ノートブック側が uvicorn の終了を待って行う。
    """
    threading.Timer(0.4, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
    return {"ok": True}


@app.get("/download/{job_id}/{line_id}")
def download_line(job_id: str, line_id: str, format: str = "wav"):
    job = _job(job_id)
    line = job.lines.get(line_id)
    if line is None:
        raise HTTPException(status_code=404, detail="line not found")
    if line.status != "done" or line.path is None or not line.path.is_file():
        raise HTTPException(status_code=409, detail="line is not ready")
    if format == "ogg":
        if line.ogg_path is None or not line.ogg_path.exists():
            raise HTTPException(status_code=404, detail="ogg is not available for this line")
        return FileResponse(line.ogg_path, media_type="audio/ogg", filename=line.ogg_path.name)
    if format != "wav":
        raise HTTPException(status_code=400, detail="format must be wav or ogg")
    return FileResponse(line.path, media_type="audio/wav", filename=line.path.name)


@app.get("/download/{job_id}")
def download_job(job_id: str):
    job = _job(job_id)
    completed = [line for line in job.lines.values() if line.path and line.path.is_file()]
    if not completed:
        raise HTTPException(status_code=409, detail="no completed lines")
    archive = job.root / "audio.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for line in completed:
            bundle.write(line.path, line.path.name)
    return FileResponse(archive, media_type="application/zip", filename="audio.zip")
