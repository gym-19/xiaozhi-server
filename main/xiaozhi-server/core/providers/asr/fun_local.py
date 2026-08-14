import os
import io
import sys
import time
import shutil
import psutil
import asyncio

from funasr import AutoModel
from config.logger import setup_logging
from typing import Optional, Tuple, List
from core.providers.asr.utils import lang_tag_filter
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType

TAG = __name__
logger = setup_logging()

MAX_RETRIES = 2
RETRY_DELAY = 1  # 重试延迟（秒）


# 捕获标准输出
class CaptureOutput:
    def __enter__(self):
        self._output = io.StringIO()
        self._original_stdout = sys.stdout
        sys.stdout = self._output

    def __exit__(self, exc_type, exc_value, traceback):
        sys.stdout = self._original_stdout
        self.output = self._output.getvalue()
        self._output.close()

        # 将捕获到的内容通过 logger 输出
        if self.output:
            logger.bind(tag=TAG).info(self.output.strip())


class ASRProvider(ASRProviderBase):
    def __init__(self, config: dict, delete_audio_file: bool):
        super().__init__()
        
        # 内存检测，要求大于2G
        min_mem_bytes = 2 * 1024 * 1024 * 1024
        try:
            total_mem = psutil.virtual_memory().total
        except RuntimeError as e:
            logger.bind(tag=TAG).warning(f"获取系统内存信息失败，跳过FunASR内存检测: {e}")
        else:
            if total_mem < min_mem_bytes:
                logger.bind(tag=TAG).error(f"可用内存不足2G，当前仅有 {total_mem / (1024*1024):.2f} MB，可能无法启动FunASR")
        
        self.interface_type = InterfaceType.LOCAL
        self.model_dir = config.get("model_dir")
        self.output_dir = config.get("output_dir")
        self.language = config.get("language", "auto")
        self.delete_audio_file = delete_audio_file

        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        with CaptureOutput():
            self.model = AutoModel(
                model=self.model_dir,
                vad_kwargs={"max_single_segment_time": 30000},
                disable_update=True,
                hub="hf",
                # device="cuda:0",  # 启用GPU加速
            )

    async def speech_to_text(
        self, opus_data: List[bytes], session_id: str, artifacts=None
    ) -> Tuple[Optional[str], Optional[str]]:
        """语音转文本主处理逻辑"""
        retry_count = 0
        
        while retry_count < MAX_RETRIES:
            try:
                if artifacts is None:
                    return "", None

                # 语音识别 - 使用线程池避免阻塞事件循环
                start_time = time.time()
                logger.bind(tag=TAG).info(
                    f"[FunASR输入] 送入模型音频: PCM {len(artifacts.pcm_bytes)}B "
                    f"(≈{len(artifacts.pcm_bytes)/32000:.2f}s), language={self.language}"
                )
                result = await asyncio.to_thread(
                    self.model.generate,
                    input=artifacts.pcm_bytes,
                    cache={},
                    language=self.language,
                    use_itn=True,
                    batch_size_s=60,
                )

                # 🔧 修复：兼容不同的 FunASR 返回格式
                try:
                    # 调试输出（看到正确格式后可以删除这几行）
                    logger.bind(tag=TAG).info(f"🐛 [调试] FunASR 返回类型: {type(result)}")
    
                    # 如果是列表，打印第一个元素的类型和内容
                    if isinstance(result, list) and len(result) > 0:
                        logger.bind(tag=TAG).info(f"🐛 [调试] 列表第一个元素类型: {type(result[0])}")
                        logger.bind(tag=TAG).info(f"🐛 [调试] 列表第一个元素内容: {result[0]}")
                        # 如果是字典，打印所有键
                        if isinstance(result[0], dict):
                            logger.bind(tag=TAG).info(f"🐛 [调试] 字典的所有键: {list(result[0].keys())}")
                    else:
                        # 不是列表，直接打印前200字符
                        logger.bind(tag=TAG).info(f"🐛 [调试] 完整内容: {str(result)[:200]}")
    
                    raw_text = ""
    
                    # 情况1: 标准格式 [{"text": "..."}]
                    if isinstance(result, list) and len(result) > 0:
                        first_item = result[0]
                        if isinstance(first_item, dict):
                            raw_text = first_item.get("text", "")
                            if not raw_text:
                                # 尝试其他可能的键
                                for key in ["sentence", "result", "transcript", "content"]:
                                    if key in first_item:
                                        raw_text = str(first_item[key])
                                        logger.bind(tag=TAG).info(f"🐛 [调试] 从键 '{key}' 获取到文本")
                                        break
                        elif isinstance(first_item, str):
                            # 可能是字符串列表 ["文本"]
                            raw_text = first_item
                        else:
                            # 其他类型转字符串
                            raw_text = str(first_item)
    
                    # 情况2: 直接返回字典 {"text": "..."}
                    elif isinstance(result, dict):
                        raw_text = result.get("text", "")
                        if not raw_text:
                            # 尝试其他可能的键
                            for key in ["sentence", "result", "transcript", "content"]:
                                if key in result:
                                    raw_text = str(result[key])
                                    logger.bind(tag=TAG).info(f"🐛 [调试] 从键 '{key}' 获取到文本")
                                    break
    
                    # 情况3: 直接返回字符串
                    elif isinstance(result, str):
                        raw_text = result
    
                    # 情况4: 未知格式
                    else:
                        logger.bind(tag=TAG).warning(f"⚠️ 未知的 FunASR 返回格式: {type(result)}")
                        raw_text = str(result)
    
                    # 过滤语言标签
                    text = lang_tag_filter(raw_text)
    
                    logger.bind(tag=TAG).info(f"✅ 最终识别结果: [{text}]")
    
                except Exception as e:
                    logger.bind(tag=TAG).error(f"❌ 解析 FunASR 结果失败: {e}", exc_info=True)
                    # 发生异常时返回空字符串，避免崩溃
                    text = ""

                
                logger.bind(tag=TAG).debug(
                    f"语音识别耗时: {time.time() - start_time:.3f}s | 结果: {text}"
                )

                return text, artifacts.file_path

            except OSError as e:
                retry_count += 1
                if retry_count >= MAX_RETRIES:
                    logger.bind(tag=TAG).error(
                        f"语音识别失败（已重试{retry_count}次）: {e}", exc_info=True
                    )
                    return "", None
                logger.bind(tag=TAG).warning(
                    f"语音识别失败，正在重试（{retry_count}/{MAX_RETRIES}）: {e}"
                )
                await asyncio.sleep(RETRY_DELAY)

            except Exception as e:
                logger.bind(tag=TAG).error(f"语音识别失败: {e}", exc_info=True)
                return "", None
        
        # while 循环结束，所有重试都失败
        return "", None
