#!/usr/bin/env python3
"""
Streaming TTS Service for OmniVoice.

实现逐片段（sentence-level）流式TTS输出，每个片段生成后立即返回，
配合交叉淡入淡出实现平滑过渡。

支持:
- WebSocket 流式传输
- SSE (Server-Sent Events) 流式传输
- 语音克隆和语音设计模式
"""

import asyncio
import base64
import io
import logging
import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncGenerator, List, Optional, Union

import torch
import torchaudio
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydub import AudioSegment
from pydub.generators import Sine
from pydub.utils import mediainfo

from omnivoice import OmniVoice, OmniVoiceGenerationConfig

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class StreamingConfig:
    """流式TTS配置"""
    # 每个chunk的目标时长（秒）
    chunk_duration: float = 3.0
    # 最小chunk时长（秒），避免生成过短的音频
    min_chunk_duration: float = 1.0
    # 交叉淡入淡出时长（秒）
    crossfade_duration: float = 0.15
    # 是否启用预热（首句快速返回）
    enable_warmup: bool = True
    # 预热chunk时长（秒）
    warmup_duration: float = 1.0
    # 扩散步数（越小越快但质量越低）
    num_step: int = 16
    # 是否预处理输出（去静音、淡入淡出）
    postprocess: bool = True
    # 随机种子（-1 表示不固定种子，每次生成不同音色；>=0 则相同参数+相同种子产出相同音色）
    seed: int = -1


@dataclass
class AudioChunk:
    """音频片段"""
    chunk_id: int
    text: str
    audio_data: bytes  # PCM int16 格式的字节数据（不带WAV头）
    sample_rate: int
    is_final: bool = False
    error: Optional[str] = None

    def to_json(self) -> dict:
        """转换为JSON格式"""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "audio": base64.b64encode(self.audio_data).decode("utf-8"),
            "sample_rate": self.sample_rate,
            "is_final": self.is_final,
            "error": self.error,
        }

    def to_sse_event(self) -> str:
        """转换为SSE格式"""
        import json
        data = json.dumps(self.to_json())
        return f"data: {data}\n\n"


@dataclass 
class TTSRequest:
    """TTS请求"""
    request_id: str
    text: str
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    instruct: Optional[str] = None
    language: Optional[str] = None
    config: StreamingConfig = field(default_factory=StreamingConfig)


# ============================================================================
# 核心流式生成器
# ============================================================================

class StreamingTTSGenerator:
    """OmniVoice流式TTS生成器"""

    def __init__(
        self,
        model: OmniVoice,
        config: StreamingConfig = None,
    ):
        self.model = model
        self.config = config or StreamingConfig()
        self.sampling_rate = model.sampling_rate

    def split_text_into_chunks(self, text: str) -> List[str]:
        """
        将文本分割成适合流式处理的chunks。
        优先在标点符号处分割，同时考虑目标时长。
        """
        from omnivoice.utils.text import chunk_text_punctuation

        # 估算每个chunk的字符数
        # 假设平均语速约 5 chars/秒
        avg_chars_per_second = 5
        chunk_len = int(self.config.chunk_duration * avg_chars_per_second)
        min_len = max(1, int(self.config.min_chunk_duration * avg_chars_per_second))

        chunks = chunk_text_punctuation(text, chunk_len, min_chunk_len=min_len)
        return chunks

    async def generate_streaming(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        language: Optional[str] = None,
    ) -> AsyncGenerator[AudioChunk, None]:
        """
        异步流式生成TTS音频。

        音色一致性策略：
        - 语音克隆模式：所有 chunk 复用同一个 voice_clone_prompt，音色天然一致
        - 语音设计模式（instruct）：模拟模型内置的 _generate_chunked 逻辑——
          第 0 个 chunk 用 instruct 生成，后续 chunk 将第 0 个 chunk 的输出
          作为参考音频，以保持音色一致性
        - 普通模式：每个 chunk 独立生成

        Args:
            text: 要合成的文本
            ref_audio: 参考音频路径（用于语音克隆）
            ref_text: 参考音频的文本
            instruct: 语音描述（用于语音设计）
            language: 语言

        Yields:
            AudioChunk: 每个生成的音频片段
        """
        # 分割文本
        chunks = self.split_text_into_chunks(text)
        if not chunks:
            return

        logger.info(f"文本已分割为 {len(chunks)} 个chunks: {chunks}")

        # 设置随机种子（保证相同参数 + 相同种子 = 相同音色）
        seed = self.config.seed
        if seed >= 0:
            torch.manual_seed(seed)
            logger.info(f"已设置随机种子: {seed}")

        # 准备生成配置
        gen_config = OmniVoiceGenerationConfig(
            num_step=self.config.num_step,
            postprocess_output=self.config.postprocess,
            denoise=ref_audio is not None,
        )

        # 创建语音克隆提示（如果提供参考音频）
        voice_prompt = None
        if ref_audio is not None:
            voice_prompt = self.model.create_voice_clone_prompt(
                ref_audio=ref_audio,
                ref_text=ref_text,
            )
            logger.info("语音克隆提示已创建，将在所有chunk中复用")

        # instruct 模式下，用于保存第一个 chunk 的输出作为后续 chunk 的参考
        first_chunk_audio = None
        first_chunk_text = None
        is_instruct_mode = instruct is not None and ref_audio is None

        try:
            for i, chunk_text in enumerate(chunks):
                is_final = (i == len(chunks) - 1)
                
                try:
                    kwargs = {
                        "text": chunk_text,
                        "language": language,
                        "generation_config": gen_config,
                    }

                    if voice_prompt is not None:
                        # 语音克隆模式：复用 voice_clone_prompt
                        kwargs["voice_clone_prompt"] = voice_prompt
                    elif is_instruct_mode and i == 0:
                        # instruct 模式第 0 个 chunk：用 instruct 生成
                        kwargs["instruct"] = instruct
                    elif is_instruct_mode and i > 0:
                        # instruct 模式后续 chunk：用第一个 chunk 的输出作为参考音频
                        # 这样模型会以第一个 chunk 的音色为基准，保持一致性
                        kwargs["ref_audio"] = (first_chunk_audio, self.sampling_rate)
                        kwargs["ref_text"] = first_chunk_text

                    # 在线程池中执行同步生成（避免阻塞事件循环）
                    loop = asyncio.get_event_loop()
                    audios = await loop.run_in_executor(
                        None,
                        lambda kw=kwargs: self.model.generate(**kw)
                    )

                    # 获取生成的音频
                    audio_tensor = audios[0]  # shape: (1, T)

                    # instruct 模式：保存第一个 chunk 的输出
                    if is_instruct_mode and i == 0:
                        first_chunk_audio = audio_tensor.clone()
                        first_chunk_text = chunk_text
                        logger.info("已保存第一个chunk的输出，后续chunk将以此作为参考音频保持音色一致")

                    # 转换为PCM字节（不带WAV头，方便客户端拼接）
                    pcm_bytes = self._tensor_to_pcm_bytes(audio_tensor)

                    # 创建音频片段
                    chunk = AudioChunk(
                        chunk_id=i,
                        text=chunk_text,
                        audio_data=pcm_bytes,
                        sample_rate=self.sampling_rate,
                        is_final=is_final,
                    )

                    logger.info(f"Chunk {i}/{len(chunks)} 生成完成: {chunk_text[:50]}... "
                                f"({len(pcm_bytes)} bytes, {audio_tensor.shape[-1]/self.sampling_rate:.2f}s)")
                    yield chunk

                except Exception as e:
                    logger.error(f"Chunk {i} 生成失败: {e}")
                    yield AudioChunk(
                        chunk_id=i,
                        text=chunk_text,
                        audio_data=b"",
                        sample_rate=self.sampling_rate,
                        is_final=is_final,
                        error=str(e),
                    )

        except asyncio.CancelledError:
            logger.info("流式生成被取消")
            raise

    def _tensor_to_wav_bytes(
        self, 
        tensor: torch.Tensor, 
        sample_rate: int,
    ) -> bytes:
        """将PyTorch tensor转换为WAV格式字节"""
        # 确保在CPU上
        if tensor.is_cuda:
            tensor = tensor.cpu()
        
        # 转换为一维 numpy数组
        if tensor.dim() == 2:
            tensor = tensor.squeeze(0)
        
        audio_np = tensor.numpy()
        
        # 标准化到 [-1, 1]
        if audio_np.max() > 1.0 or audio_np.min() < -1.0:
            audio_np = audio_np / max(abs(audio_np.max()), abs(audio_np.min()))
        
        # 转换为int16
        audio_int16 = (audio_np * 32767).astype("int16")
        
        # 创建BytesIO对象
        buffer = io.BytesIO()
        
        # 保存为WAV
        tensor_wav = torch.from_numpy(audio_int16).unsqueeze(0)
        torchaudio.save(
            buffer, 
            tensor_wav, 
            sample_rate,
            format="wav",
            bits_per_sample=16,
        )
        
        return buffer.getvalue()

    def _tensor_to_pcm_bytes(
        self,
        tensor: torch.Tensor,
    ) -> bytes:
        """将PyTorch tensor转换为原始PCM int16字节（不带WAV头）"""
        if tensor.is_cuda:
            tensor = tensor.cpu()
        
        if tensor.dim() == 2:
            tensor = tensor.squeeze(0)
        
        audio_np = tensor.numpy()
        
        if audio_np.max() > 1.0 or audio_np.min() < -1.0:
            audio_np = audio_np / max(abs(audio_np.max()), abs(audio_np.min()))
        
        audio_int16 = (audio_np * 32767).astype("int16")
        return audio_int16.tobytes()


# ============================================================================
# FastAPI 服务
# ============================================================================

# 全局模型实例（必须在 lifespan 之前声明）
_model: Optional[OmniVoice] = None
_generator: Optional[StreamingTTSGenerator] = None


@asynccontextmanager
async def lifespan(app):
    """应用生命周期：启动时自动加载模型，关闭时释放资源"""
    global _model, _generator
    
    logger.info("OmniVoice Streaming TTS 服务启动中...")
    
    # 从环境变量读取自动加载配置（由启动脚本设置）
    auto_model_path = os.environ.get("OMNIVOICE_MODEL_PATH", "")
    auto_device = os.environ.get("OMNIVOICE_DEVICE", "auto")
    
    if auto_model_path:
        logger.info(f"自动加载模型: {auto_model_path} (设备: {auto_device})")
        try:
            device = auto_device
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                elif torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            
            _model = OmniVoice.from_pretrained(
                auto_model_path,
                device_map=device,
                dtype=torch.float16,
                load_asr=False,
            )
            logger.info(f"模型加载成功! 采样率: {_model.sampling_rate} Hz, 设备: {device}")
        except Exception as e:
            logger.error(f"模型自动加载失败: {e}")
            logger.info("可通过 POST /load-model 端点手动加载模型")
    else:
        logger.info("未指定模型路径，请通过 POST /load-model 端点加载模型")
    
    yield  # 应用运行中
    
    # 关闭时释放资源
    logger.info("释放模型资源...")
    _model = None
    _generator = None


app = FastAPI(
    title="OmniVoice Streaming TTS",
    description="OmniVoice流式TTS服务API",
    version="1.0.0",
    lifespan=lifespan,
)


def get_model() -> OmniVoice:
    """获取或加载模型"""
    global _model
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="模型未加载，请先调用 /load-model 端点"
        )
    return _model


def get_generator() -> StreamingTTSGenerator:
    """获取或创建生成器"""
    global _generator
    model = get_model()
    if _generator is None:
        _generator = StreamingTTSGenerator(model)
    return _generator


# ============================================================================
# 管理接口
# ============================================================================

@app.post("/load-model")
async def load_model(
    model_path: str = "k2-fsa/OmniVoice",
    device: str = "auto",
    dtype: str = "float16",
    load_asr: bool = False,
):
    """
    加载OmniVoice模型。
    
    Args:
        model_path: 模型路径或HuggingFace repo ID
        device: 设备 ("auto", "cuda", "mps", "cpu")
        dtype: 数据类型 ("float16", "float32")
        load_asr: 是否加载ASR模型（用于自动转录）
    """
    global _model, _generator

    # 自动选择设备
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # 选择数据类型
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "half": torch.float16,
    }
    torch_dtype = dtype_map.get(dtype, torch.float16)

    logger.info(f"加载模型: {model_path}, 设备: {device}, 数据类型: {torch_dtype}")

    try:
        _model = OmniVoice.from_pretrained(
            model_path,
            device_map=device,
            dtype=torch_dtype,
            load_asr=load_asr,
        )
        _generator = None  # 重置生成器
        logger.info(f"模型加载成功! 采样率: {_model.sampling_rate} Hz")

        return {
            "status": "success",
            "message": f"模型已加载到 {device}",
            "sampling_rate": _model.sampling_rate,
            "device": device,
        }
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model-info")
async def get_model_info():
    """获取模型信息"""
    model = get_model()
    return {
        "sampling_rate": model.sampling_rate,
        "supported_languages": list(model.supported_language_ids()),
        "device": str(model.device),
    }


@app.post("/update-config")
async def update_config(config: StreamingConfig):
    """更新流式生成配置"""
    global _generator
    model = get_model()
    _generator = StreamingTTSGenerator(model, config)
    return {"status": "success", "config": config}


# ============================================================================
# WebSocket 流式接口
# ============================================================================

@app.websocket("/ws/tts")
async def websocket_tts(websocket: WebSocket):
    """
    WebSocket流式TTS接口。

    客户端发送JSON格式请求:
    {
        "text": "要合成的文本",
        "ref_audio": "参考音频路径(可选)",
        "ref_text": "参考音频文本(可选)",
        "instruct": "语音描述(可选)",
        "language": "语言(可选)",
        "config": {
            "chunk_duration": 3.0,
            "num_step": 16,
            ...
        }
    }

    服务端发送AudioChunk格式数据:
    {
        "chunk_id": 0,
        "text": "chunk文本",
        "audio": "base64编码的PCM int16音频（不带WAV头）",
        "sample_rate": 24000,
        "is_final": false,
        "error": null
    }
    """
    await websocket.accept()
    logger.info("WebSocket连接已建立")

    try:
        # 接收请求
        request_data = await websocket.receive_json()
        request_id = str(uuid.uuid4())

        # 解析请求
        text = request_data.get("text", "")
        if not text:
            await websocket.send_json({"error": "text is required"})
            return

        ref_audio = request_data.get("ref_audio")
        ref_text = request_data.get("ref_text")
        instruct = request_data.get("instruct")
        language = request_data.get("language")
        
        # 解析配置
        config_data = request_data.get("config", {})
        config = StreamingConfig(**config_data)

        logger.info(f"请求 {request_id}: {len(text)} 字符")

        # 创建生成器
        model = get_model()
        generator = StreamingTTSGenerator(model, config)

        # 流式生成
        async for chunk in generator.generate_streaming(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            instruct=instruct,
            language=language,
        ):
            # 发送音频chunk
            await websocket.send_json(chunk.to_json())

    except WebSocketDisconnect:
        logger.info("WebSocket连接断开")
    except Exception as e:
        logger.error(f"WebSocket错误: {e}")
        try:
            await websocket.send_json({"error": str(e)})
        except:
            pass


# ============================================================================
# SSE 流式接口
# ============================================================================

@app.post("/stream-sse")
async def stream_sse(
    text: str,
    ref_audio: Optional[str] = None,
    ref_text: Optional[str] = None,
    instruct: Optional[str] = None,
    language: Optional[str] = None,
    chunk_duration: float = 3.0,
    num_step: int = 16,
    seed: int = -1,
):
    """
    Server-Sent Events流式TTS接口。

    返回SSE格式的流式音频响应。
    每个事件包含一个音频chunk的base64编码数据。
    """
    if not text:
        raise HTTPException(status_code=400, detail="text is required")

    config = StreamingConfig(
        chunk_duration=chunk_duration,
        num_step=num_step,
        seed=seed,
    )

    generator = get_generator()

    async def event_generator():
        async for chunk in generator.generate_streaming(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            instruct=instruct,
            language=language,
        ):
            yield chunk.to_sse_event()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用nginx缓冲
        },
    )


# ============================================================================
# REST 流式接口（分块传输）
# ============================================================================

@app.post("/stream-chunks")
async def stream_chunks(request: TTSRequest):
    """
    分块传输流式TTS接口。

    通过多个chunk返回完整音频，每个chunk是独立的WAV文件。
    使用Transfer-Encoding: chunked 实现流式输出。
    """
    generator = get_generator()

    async def generate_chunks():
        import json
        
        async for chunk in generator.generate_streaming(
            text=request.text,
            ref_audio=request.ref_audio,
            ref_text=request.ref_text,
            instruct=request.instruct,
            language=request.language,
        ):
            # 发送JSON头
            header = json.dumps({
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "is_final": chunk.is_final,
                "error": chunk.error,
            })
            yield f"{len(header)}\r\n{header}\r\n".encode()
            
            # 发送音频数据
            if chunk.audio_data:
                yield f"{len(chunk.audio_data)}\r\n".encode()
                yield chunk.audio_data
                yield b"\r\n"

    return StreamingResponse(
        generate_chunks(),
        media_type="application/octet-stream",
        headers={
            "Transfer-Encoding": "chunked",
            "Cache-Control": "no-cache",
        },
    )


# ============================================================================
# 同步TTS接口（一次性返回完整音频）
# ============================================================================

@app.post("/tts/sync")
async def tts_sync(
    text: str,
    ref_audio: Optional[str] = None,
    ref_text: Optional[str] = None,
    instruct: Optional[str] = None,
    language: Optional[str] = None,
    num_step: int = 32,
    seed: int = -1,
):
    """
    同步TTS接口：一次性生成完整音频并返回WAV文件。
    
    适用于短文本或不需要流式的场景。
    """
    # 设置随机种子
    if seed >= 0:
        torch.manual_seed(seed)
    
    model = get_model()
    
    gen_config = OmniVoiceGenerationConfig(
        num_step=num_step,
        denoise=ref_audio is not None,
    )
    
    kwargs = {
        "text": text,
        "language": language,
        "generation_config": gen_config,
    }
    
    if ref_audio:
        voice_prompt = model.create_voice_clone_prompt(
            ref_audio=ref_audio,
            ref_text=ref_text,
        )
        kwargs["voice_clone_prompt"] = voice_prompt
    
    if instruct and not ref_audio:
        kwargs["instruct"] = instruct
    
    # 在线程池中执行同步生成
    loop = asyncio.get_event_loop()
    audios = await loop.run_in_executor(
        None,
        lambda: model.generate(**kwargs)
    )
    
    audio_tensor = audios[0]
    
    # 转换为WAV字节
    generator = StreamingTTSGenerator(model)
    wav_bytes = generator._tensor_to_wav_bytes(audio_tensor, model.sampling_rate)
    
    return StreamingResponse(
        io.BytesIO(wav_bytes),
        media_type="audio/wav",
        headers={
            "Content-Disposition": "attachment; filename=tts_output.wav",
        },
    )


# ============================================================================
# 健康检查
# ============================================================================

@app.get("/health")
async def health_check():
    """健康检查接口"""
    global _model
    return {
        "status": "healthy" if _model is not None else "model_not_loaded",
        "model_loaded": _model is not None,
    }


@app.get("/")
async def root():
    """根路径"""
    return {
        "service": "OmniVoice Streaming TTS",
        "version": "1.0.0",
        "model_loaded": _model is not None,
        "endpoints": {
            "POST /load-model": "加载模型",
            "GET /model-info": "获取模型信息",
            "POST /update-config": "更新配置",
            "WebSocket /ws/tts": "WebSocket流式TTS（语音克隆+语音设计）",
            "POST /stream-sse": "SSE流式TTS",
            "POST /stream-chunks": "分块流式TTS",
            "POST /tts/sync": "同步TTS（一次性返回完整WAV）",
            "GET /health": "健康检查",
        },
    }


# ============================================================================
# 客户端示例
# ============================================================================

def websocket_client_example():
    """
    WebSocket客户端示例代码
    """
    return '''
import websockets
import json
import base64
import wave

async def stream_tts():
    uri = "ws://localhost:8000/ws/tts"
    
    async with websockets.connect(uri) as ws:
        # 发送请求
        request = {
            "text": "Hello, this is a streaming TTS example. How are you today?",
            "language": "en",
            "config": {
                "chunk_duration": 2.0,
                "num_step": 16,
            }
        }
        await ws.send(json.dumps(request))
        
        # 接收流式响应
        chunk_count = 0
        with wave.open(f"output_{chunk_count}.wav", "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            
            async for response in ws:
                data = json.loads(response)
                
                if "error" in data and data["error"]:
                    print(f"Error: {data['error']}")
                    break
                
                # 解码并保存音频
                audio_bytes = base64.b64decode(data["audio"])
                wf.writeframes(audio_bytes)
                
                print(f"Received chunk {data['chunk_id']}: {data['text'][:30]}...")
                
                if data["is_final"]:
                    print("Stream completed!")
                    break
                
                chunk_count += 1

if __name__ == "__main__":
    import asyncio
    asyncio.run(stream_tts())
'''


# ============================================================================
# 主入口
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser(description="OmniVoice Streaming TTS Server")
    parser.add_argument("--host", default="0.0.0.0", help="服务器地址")
    parser.add_argument("--port", type=int, default=8888, help="服务器端口")
    parser.add_argument("--model", default="k2-fsa/OmniVoice", help="模型路径（启动时自动加载），传空字符串则不自动加载")
    parser.add_argument("--device", default="auto", help="设备 (auto/cuda/cpu/mps)")
    parser.add_argument("--no-auto-load", action="store_true", help="启动时不自动加载模型")
    parser.add_argument("--reload", action="store_true", help="开发模式（热重载）")
    
    args = parser.parse_args()

    # 通过环境变量传递配置（uvicorn 用字符串引用时会重新导入模块，
    # 全局变量会重置，环境变量则可跨导入持久化）
    if not args.no_auto_load and args.model:
        os.environ["OMNIVOICE_MODEL_PATH"] = args.model
        os.environ["OMNIVOICE_DEVICE"] = args.device
    else:
        os.environ.pop("OMNIVOICE_MODEL_PATH", None)

    # 启动服务器
    uvicorn.run(
        "omnivoice_streaming_server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )
