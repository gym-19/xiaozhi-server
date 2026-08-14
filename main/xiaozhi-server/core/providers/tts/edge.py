import os
import sys
import uuid
import asyncio
import edge_tts
from datetime import datetime
from config.logger import setup_logging
from core.providers.tts.base import TTSProviderBase

# 🔧 在导入 pydub 之前配置 ffmpeg
try:
    import imageio_ffmpeg
    _ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if _ffmpeg_exe and os.path.exists(_ffmpeg_exe):
        _ffmpeg_dir = os.path.dirname(_ffmpeg_exe)
        
        # 方法1：设置环境变量
        os.environ['PATH'] = _ffmpeg_dir + os.pathsep + os.environ.get('PATH', '')
        os.environ['FFMPEG_BINARY'] = _ffmpeg_exe
        
        # 方法2：直接告诉 pydub（这是关键！）
        from pydub import AudioSegment
        AudioSegment.converter = _ffmpeg_exe
        AudioSegment.ffmpeg = _ffmpeg_exe
        AudioSegment.ffprobe = _ffmpeg_exe
        
        print(f"✅ EdgeTTS 已配置 ffmpeg: {_ffmpeg_exe}")
except Exception as e:
    print(f"⚠️ EdgeTTS ffmpeg 配置失败: {e}")

TAG = __name__
logger = setup_logging()


class TTSProvider(TTSProviderBase):
    TTS_PARAM_CONFIG = [
        ("ttsVolume", "volume", 0, 100, 50, int),
        ("ttsRate", "speech_rate", -100, 100, 0, int),
        ("ttsPitch", "pitch_rate", -100, 100, 0, int),
    ]

    def __init__(self, config, delete_audio_file):
        super().__init__(config, delete_audio_file)
        if config.get("private_voice"):
            self.voice = config.get("private_voice")
        else:
            self.voice = config.get("voice")
        self.audio_file_type = config.get("format", "mp3")

        volume = config.get("volume", "50")
        self.volume = int(volume) if volume else 50

        speech_rate = config.get("rate", "0")
        self.speech_rate = int(speech_rate) if speech_rate else 0

        pitch_rate = config.get("pitch", "0")
        self.pitch_rate = int(pitch_rate) if pitch_rate else 0

        # 应用百分比调整
        self._apply_percentage_params(config)

        self.edge_rate = f"{self.speech_rate:+}%"
        self.edge_volume = f"{self.volume:+}%"
        self.edge_pitch = f"{self.pitch_rate:+}Hz"

    def generate_filename(self, extension=".mp3"):
        return os.path.join(
            self.output_file,
            f"tts-{datetime.now().date()}@{uuid.uuid4().hex}{extension}",
        )

    async def text_to_speak(self, text, output_file):
        try:
            logger.bind(tag=TAG).info(f"🎤 EdgeTTS 开始合成: text=[{text[:50]}...], output_file={output_file}")
        
            # 验证输出路径
            if output_file:
                output_dir = os.path.dirname(output_file)
                logger.bind(tag=TAG).debug(f"📁 输出目录: {output_dir}")
                
                # 如果目录为空（output_file 没有目录部分），使用当前目录
                if not output_dir:
                    output_dir = "."
                    output_file = os.path.join(output_dir, output_file)
                    logger.bind(tag=TAG).warning(f"⚠️ 输出文件没有目录部分，使用当前目录: {output_file}")
            
                # 创建目录
                try:
                    os.makedirs(output_dir, exist_ok=True)
                    logger.bind(tag=TAG).debug(f"✅ 目录已就绪: {output_dir}")
                except Exception as mkdir_err:
                    logger.bind(tag=TAG).error(f"❌ 创建目录失败: {mkdir_err}")
                    raise
        
            # 创建 EdgeTTS 通信对象
            communicate = edge_tts.Communicate(
                text,
                voice=self.voice,
                rate=self.edge_rate,
                volume=self.edge_volume,
                pitch=self.edge_pitch,
            )
            logger.bind(tag=TAG).debug(f"✅ EdgeTTS Communicate 对象已创建")
            
            if output_file:
                # 流式写入音频数据到文件
                chunk_count = 0
                total_bytes = 0
                
                with open(output_file, "wb") as f:
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            f.write(chunk["data"])
                            chunk_count += 1
                            total_bytes += len(chunk["data"])
            
                logger.bind(tag=TAG).info(f"✅ EdgeTTS 写入完成: {chunk_count} 个音频块, 共 {total_bytes} 字节")
            
                # 验证文件是否存在
                if os.path.exists(output_file):
                    file_size = os.path.getsize(output_file)
                    logger.bind(tag=TAG).info(f"✅ 音频文件已生成: {output_file} ({file_size} bytes)")
                    return output_file
                else:
                    logger.bind(tag=TAG).error(f"❌ 文件未生成: {output_file}")
                    raise Exception(f"文件未生成: {output_file}")
            else:
                # 返回音频二进制数据
                audio_bytes = b""
                chunk_count = 0
            
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_bytes += chunk["data"]
                        chunk_count += 1
            
                logger.bind(tag=TAG).info(f"✅ EdgeTTS 内存模式完成: {chunk_count} 个音频块, 共 {len(audio_bytes)} 字节")
                return audio_bytes
            
        except FileNotFoundError as e:
            error_msg = f"❌ 文件操作失败（可能是路径问题）: {e}"
            logger.bind(tag=TAG).error(error_msg)
            import traceback
            logger.bind(tag=TAG).error(traceback.format_exc())
            raise Exception(error_msg)
        except Exception as e:
            error_msg = f"❌ Edge TTS 请求失败: {e}"
            logger.bind(tag=TAG).error(error_msg)
            import traceback
            logger.bind(tag=TAG).error(traceback.format_exc())
            raise Exception(error_msg)
