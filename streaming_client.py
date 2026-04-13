#!/usr/bin/env python3
"""
OmniVoice Streaming TTS 客户端示例

提供多种客户端实现：
1. WebSocket客户端 - 实时流式播放
2. SSE客户端 - 事件流处理
3. 命令行工具 - 快速测试
"""

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import websockets

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================================
# 工具函数
# ============================================================================

def _save_wav_file(audio_bytes: bytes, output_path: str, sample_rate: int = 24000):
    """
    将原始PCM音频字节保存为WAV文件。
    
    Args:
        audio_bytes: 原始PCM int16 音频数据
        output_path: 输出文件路径
        sample_rate: 采样率
    """
    import wave
    
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)


# 全局音频输出流（用于流式播放时跨 chunk 保持连续）
_audio_stream = None
_playback_disabled = False  # 无音频设备时标记，避免反复打印警告


def play_audio_realtime(audio_bytes: bytes, sample_rate: int = 24000):
    """
    实时播放PCM音频（Linux/macOS）
    
    audio_bytes 为原始PCM int16 字节数据。
    使用 OutputStream 实现跨 chunk 无缝连续播放。
    无音频设备时自动降级为静默模式，不影响流式合成和保存。
    
    依赖: pip install sounddevice
    """
    global _audio_stream, _playback_disabled
    
    if _playback_disabled:
        return
    
    try:
        import sounddevice as sd
        
        # 将PCM int16字节转换为float32数组
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32767.0
        
        # 首次调用时创建输出流，后续 chunk 复用同一个流
        if _audio_stream is None:
            _audio_stream = sd.OutputStream(
                samplerate=sample_rate,
                channels=1,
                dtype='float32',
            )
            _audio_stream.start()
            logger.info("音频输出流已启动")
        
        # 将数据写入流（非阻塞，内部缓冲）
        _audio_stream.write(audio_np.reshape(-1, 1))
        
    except Exception as e:
        _playback_disabled = True
        _audio_stream = None
        logger.warning(f"实时播放不可用，已切换为静默模式: {e}")
        if isinstance(e, ImportError):
            logger.info("安装命令: pip install sounddevice")
        elif "PortAudio" in str(e):
            logger.info("安装PortAudio: apt-get install libportaudio2")
        elif "device" in str(e).lower():
            logger.info("无可用音频输出设备（常见于Docker/无头服务器），音频将仅保存到文件")


def stop_audio_stream():
    """停止并关闭音频输出流"""
    global _audio_stream
    if _audio_stream is not None:
        _audio_stream.stop()
        _audio_stream.close()
        _audio_stream = None
        logger.info("音频输出流已关闭")


# ============================================================================
# WebSocket 客户端
# ============================================================================

class WebSocketTTSClient:
    """WebSocket TTS客户端"""
    
    def __init__(
        self,
        server_url: str = "ws://localhost:8000/ws/tts",
        output_dir: str = "./output",
        play_realtime: bool = False,
    ):
        self.server_url = server_url
        self.output_dir = Path(output_dir)
        self.play_realtime = play_realtime
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    async def synthesize(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        language: Optional[str] = None,
        chunk_duration: float = 3.0,
        num_step: int = 16,
        seed: int = -1,
        output_file: Optional[str] = None,
        timeout: float = 60.0,
    ) -> str:
        """
        发送TTS请求并流式接收音频
        
        Args:
            text: 要合成的文本
            ref_audio: 参考音频路径（语音克隆）
            ref_text: 参考音频文本
            instruct: 语音描述（语音设计）
            language: 语言
            chunk_duration: 每个chunk的时长（秒）
            num_step: 扩散步数
            seed: 随机种子（-1不固定，>=0则相同种子产出相同音色）
            output_file: 输出文件路径
            timeout: WebSocket连接超时时间（秒）
        
        Returns:
            输出文件路径
        """
        request = {
            "text": text,
            "ref_audio": ref_audio,
            "ref_text": ref_text,
            "instruct": instruct,
            "language": language,
            "config": {
                "chunk_duration": chunk_duration,
                "num_step": num_step,
                "seed": seed,
            }
        }
        
        # 生成输出文件名
        if output_file is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = str(self.output_dir / f"tts_{timestamp}.wav")
        
        chunk_count = 0
        all_audio_bytes = []  # 累积所有chunk的音频数据
        
        try:
            logger.info(f"正在连接到 {self.server_url} ...")
            async with websockets.connect(
                self.server_url,
                open_timeout=timeout,
                close_timeout=10.0,
            ) as ws:
                logger.info("连接成功，发送请求...")
                await ws.send(json.dumps(request))
                logger.info("请求已发送，等待响应...")
                
                while True:
                    try:
                        # 每个chunk的超时设置为5分钟（TTS生成可能较慢）
                        response = await asyncio.wait_for(ws.recv(), timeout=300.0)
                    except asyncio.TimeoutError:
                        logger.warning("等待响应超时，继续等待...")
                        continue
                    
                    data = json.loads(response)
                    
                    if "error" in data and data["error"]:
                        raise Exception(f"服务端错误: {data['error']}")
                    
                    # 解码音频
                    audio_bytes = base64.b64decode(data["audio"])
                    all_audio_bytes.append(audio_bytes)
                    
                    # 实时播放（可选）
                    if self.play_realtime:
                        play_audio_realtime(audio_bytes, data["sample_rate"])
                    
                    logger.info(
                        f"Chunk {data['chunk_id']}: {len(audio_bytes)} bytes "
                        f"[{data['text'][:30]}...]"
                    )
                    
                    if data.get("is_final"):
                        logger.info("流式生成完成!")
                        break
                    
                    chunk_count += 1
                        
        except asyncio.TimeoutError:
            logger.error(f"连接超时: 无法连接到 {self.server_url}")
            logger.info("请检查: 1) 服务器是否运行  2) IP/端口是否正确  3) 防火墙设置")
            raise
        except ConnectionRefusedError:
            logger.error(f"连接被拒绝: {self.server_url}")
            logger.info("请确保服务器已启动")
            raise
        except Exception as e:
            logger.error(f"WebSocket错误: {type(e).__name__}: {e}")
            raise
        
        # 合并所有chunk并保存为单个WAV文件
        if all_audio_bytes:
            combined_audio = b"".join(all_audio_bytes)
            _save_wav_file(combined_audio, output_file, 24000)
        
        return output_file


# ============================================================================
# SSE 客户端
# ============================================================================

class SSETTSClient:
    """Server-Sent Events TTS客户端"""
    
    def __init__(
        self,
        server_url: str = "http://localhost:8000",
        output_dir: str = "./output",
    ):
        self.server_url = server_url
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def synthesize(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        language: Optional[str] = None,
        chunk_duration: float = 3.0,
        num_step: int = 16,
        seed: int = -1,
        output_file: Optional[str] = None,
    ) -> str:
        """发送SSE TTS请求"""
        
        if output_file is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = str(self.output_dir / f"tts_{timestamp}.wav")
        
        # 准备请求
        params = {
            "text": text,
            "chunk_duration": chunk_duration,
            "num_step": num_step,
            "seed": seed,
        }
        if ref_audio:
            params["ref_audio"] = ref_audio
        if ref_text:
            params["ref_text"] = ref_text
        if instruct:
            params["instruct"] = instruct
        if language:
            params["language"] = language
        
        chunk_count = 0
        all_audio_bytes = []  # 累积所有chunk的PCM数据
        
        try:
            with requests.post(
                f"{self.server_url}/stream-sse",
                json=params,
                stream=True,
                timeout=None,
            ) as response:
                response.raise_for_status()
                
                for line in response.iter_lines():
                    if line:
                        line = line.decode("utf-8")
                        
                        if line.startswith("data: "):
                            data_str = line[6:]  # 去掉 "data: " 前缀
                            data = json.loads(data_str)
                            
                            # 解码音频（PCM int16字节）
                            audio_bytes = base64.b64decode(data["audio"])
                            all_audio_bytes.append(audio_bytes)
                            
                            logger.info(f"Chunk {data['chunk_id']}: {data['text'][:30]}...")
                            
                            if data.get("is_final"):
                                break
                            
                            chunk_count += 1
                            
        except requests.exceptions.RequestException as e:
            logger.error(f"请求失败: {e}")
            raise
        
        # 合并所有chunk并保存为单个WAV文件
        if all_audio_bytes:
            combined_audio = b"".join(all_audio_bytes)
            _save_wav_file(combined_audio, output_file, 24000)
        
        return output_file


# ============================================================================
# 同步HTTP客户端（简单测试）
# ============================================================================

class SyncTTSClient:
    """同步HTTP TTS客户端（一次性返回完整音频）"""
    
    def __init__(self, server_url: str = "http://localhost:8000"):
        self.server_url = server_url
    
    def synthesize(
        self,
        text: str,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        instruct: Optional[str] = None,
        language: Optional[str] = None,
        num_step: int = 32,
        output_file: str = "output.wav",
    ) -> str:
        """同步合成（等待完整结果）"""
        
        params = {
            "text": text,
            "num_step": num_step,
        }
        if ref_audio:
            params["ref_audio"] = ref_audio
        if ref_text:
            params["ref_text"] = ref_text
        if instruct:
            params["instruct"] = instruct
        if language:
            params["language"] = language
        
        try:
            response = requests.post(
                f"{self.server_url}/tts/sync",
                json=params,
                timeout=300,
            )
            response.raise_for_status()
            
            with open(output_file, "wb") as f:
                f.write(response.content)
            
            logger.info(f"音频已保存到 {output_file}")
            
        except requests.exceptions.RequestException as e:
            logger.error(f"请求失败: {e}")
            raise
        
        return output_file


# ============================================================================
# 命令行工具
# ============================================================================

async def main_async():
    parser = argparse.ArgumentParser(description="OmniVoice Streaming TTS 客户端")
    
    subparsers = parser.add_subparsers(dest="command", help="命令")
    
    # 流式合成命令
    stream_parser = subparsers.add_parser("stream", help="流式合成")
    stream_parser.add_argument("--text", default="哎呀妈呀，你说这大冷天儿的，搁屋里头猫着多好，非得出去嘚瑟啥。外头那风刮得跟刀子似的，冻得我直哆嗦。你瞅瞅隔壁老王，穿个大棉袄还说不冷，我看他那嘴都冻紫了还在那儿硬撑呢。行了行了，赶紧进屋整点热乎的，整锅酸菜炖粉条，再整二两小烧，那才叫一个得劲儿呢。", help="要合成的文本")
    stream_parser.add_argument("--server", default="ws://localhost:8000/ws/tts", help="WebSocket服务器地址")
    stream_parser.add_argument("--output", "-o", help="输出文件路径")
    stream_parser.add_argument("--ref-audio", help="参考音频路径")
    stream_parser.add_argument("--ref-text", help="参考音频文本")
    stream_parser.add_argument("--instruct", help="语音描述")
    stream_parser.add_argument("--language", help="语言")
    stream_parser.add_argument("--chunk-duration", type=float, default=3.0, help="每个chunk的时长")
    stream_parser.add_argument("--num-step", type=int, default=16, help="扩散步数")
    stream_parser.add_argument("--seed", type=int, default=-1, help="随机种子(-1不固定，>=0则相同种子产出相同音色)")
    stream_parser.add_argument("--timeout", type=float, default=60.0, help="连接超时时间(秒)")
    stream_parser.add_argument("--play", action="store_true", help="实时播放")
    
    # SSE命令
    sse_parser = subparsers.add_parser("sse", help="SSE流式合成")
    sse_parser.add_argument("--text", required=True, help="要合成的文本")
    sse_parser.add_argument("--server", default="http://localhost:8000", help="服务器地址")
    sse_parser.add_argument("--output", "-o", help="输出文件路径")
    sse_parser.add_argument("--ref-audio", help="参考音频路径")
    sse_parser.add_argument("--ref-text", help="参考音频文本")
    sse_parser.add_argument("--instruct", help="语音描述")
    sse_parser.add_argument("--language", help="语言")
    sse_parser.add_argument("--chunk-duration", type=float, default=3.0, help="chunk时长")
    sse_parser.add_argument("--num-step", type=int, default=16, help="扩散步数")
    sse_parser.add_argument("--seed", type=int, default=-1, help="随机种子(-1不固定，>=0则相同种子产出相同音色)")
    
    # 加载模型命令
    load_parser = subparsers.add_parser("load", help="加载模型")
    load_parser.add_argument("--model", default="k2-fsa/OmniVoice", help="模型路径")
    load_parser.add_argument("--server", default="http://localhost:8000", help="服务器地址")
    load_parser.add_argument("--device", default="auto", help="设备")
    
    # 状态检查命令
    status_parser = subparsers.add_parser("status", help="查看服务状态")
    status_parser.add_argument("--server", default="http://localhost:8000", help="服务器地址")
    
    args = parser.parse_args()
    
    if args.command == "load":
        # 加载模型
        response = requests.post(
            f"{args.server}/load-model",
            json={
                "model_path": args.model,
                "device": args.device,
            }
        )
        print(json.dumps(response.json(), indent=2))
        
    elif args.command == "status":
        # 查看状态
        response = requests.get(f"{args.server}/health")
        print(json.dumps(response.json(), indent=2))
        
        response = requests.get(f"{args.server}/model-info")
        print(json.dumps(response.json(), indent=2))
        
    elif args.command == "stream":
        client = WebSocketTTSClient(
            server_url=args.server,
            play_realtime=args.play,
        )
        output_file = await client.synthesize(
            text=args.text,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            instruct=args.instruct,
            language=args.language,
            chunk_duration=args.chunk_duration,
            num_step=args.num_step,
            seed=args.seed,
            output_file=args.output,
            timeout=args.timeout,
        )
        stop_audio_stream()
        print(f"\n音频已保存到: {output_file}")
        
    elif args.command == "sse":
        client = SSETTSClient(server_url=args.server)
        output_file = client.synthesize(
            text=args.text,
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            instruct=args.instruct,
            language=args.language,
            chunk_duration=args.chunk_duration,
            num_step=args.num_step,
            seed=args.seed,
            output_file=args.output,
        )
        stop_audio_stream()
        print(f"\n音频已保存到: {output_file}")
        
    else:
        parser.print_help()


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
