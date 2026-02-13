# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""
MLX (Apple Silicon) Backend Implementation.
Uses mlx-audio for optimized inference on Mac.
"""

import os
import logging
import sys
import shutil
import time
import re
import gc
import asyncio
from typing import Optional, Tuple, List, Dict, Any
from pathlib import Path
import numpy as np

from .base import TTSBackend
from transformers import AutoTokenizer, PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

# Suppress warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model
    from mlx_audio.tts.generate import generate_audio
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False
    logger.warning("mlx_audio not found. MlxBackend will not work.")


class MlxBackend(TTSBackend):
    """
    Backend using mlx-audio for Apple Silicon (Mac).
    """

    def __init__(self, model_path: str = "../qwen3-tts-apple-silicon/models/Qwen3-TTS-12Hz-1.7B-Base-8bit"):
        """
        Initialize the MLX backend.
        
        Args:
           model_path: Path to the converted MLX model directory.
        """
        super().__init__()
        self.model_path = model_path
        self._ready = False
        self._init_lock = asyncio.Lock()
        # Default supported voices lookup could be improved by scanning model config if available
        # For now, we use a basic set or what the model provides.
        self._supported_voices = ["Vivian", "Ryan", "Sophia", "Isabella", "Evan", "Lily"]

    async def initialize(self) -> None:
        async with self._init_lock:
            if self._ready:
                return

            if not MLX_AVAILABLE:
                raise RuntimeError("mlx-audio library not found. Please install it to use MlxBackend.")

            logger.info(f"Loading MLX model from {self.model_path}...")
            
            # Helper to find model path
            self.model_path = self._resolve_model_path(self.model_path)
            
            try:
                model_path_obj = Path(self.model_path).resolve()
                logger.info(f"Loading MLX model from {model_path_obj}...")
                self.model_path = str(model_path_obj)
                
                self.model = load_model(model_path_obj)
                
                # Verification
                if not hasattr(self.model, "tokenizer") or self.model.tokenizer is None:
                    # Last resort manual load if hook failed
                    logger.warning("Tokenizer missing after load_model. Manual load fallback...")
                    from transformers import AutoTokenizer
                    self.model.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                
                if not hasattr(self.model, "speech_tokenizer") or self.model.speech_tokenizer is None:
                    # Try hook if speech tokenizer is missing
                    if hasattr(self.model, "post_load_hook"):
                        logger.warning("Speech tokenizer missing. Running post_load_hook manually...")
                        self.model.post_load_hook(self.model, model_path_obj)

                if self.model.tokenizer is None or self.model.speech_tokenizer is None:
                    raise RuntimeError("Failed to initialize model components (tokenizer/speech_tokenizer).")

                self._ready = True
                self.device = "mps"
                self.dtype = "float16"
                logger.info(f"MLX model loaded successfully from {self.model_path}")
            except Exception as e:
                logger.error(f"Failed to load MLX model from {self.model_path}: {e}")
                raise RuntimeError(f"Failed to initialize MLX backend: {e}")

    def _resolve_model_path(self, path: str) -> str:
        """
        Resolve the model path, checking local directories and sibling projects.
        """
        # If it exists as is, return it
        if os.path.exists(path):
            return path
            
        # Common locations to check
        search_paths = [
            os.getcwd(),
            os.path.join(os.getcwd(), "models"),
        ]
        
        # If path is a HF ID like "Qwen/Qwen3-TTS-12Hz-1.7B-Base", 
        # check if the basename exists in search paths
        basename = os.path.basename(path)
        
        # Also check for "-8bit" suffix often used in MLX conversions
        possible_names = [path, basename]
        if not basename.endswith("-8bit"):
            possible_names.append(f"{basename}-8bit")
        
        for search_base in search_paths:
            if not os.path.exists(search_base):
                continue
                
            for name in possible_names:
                candidate = os.path.join(search_base, name)
                if os.path.exists(candidate):
                    return candidate



                    
        return path

    async def generate_speech(
        self,
        text: str,
        voice: str,
        language: str = "Auto",
        instruct: Optional[str] = None,
        speed: float = 1.0,
    ) -> Tuple[np.ndarray, int]:
        
        if not self._ready:
            await self.initialize()

        # mlx-audio generate_audio keeps the model in memory but writes to file.
        # We need to adapt this to return numpy array. 
        # Looking at mlx_audio/tts/generate.py might provide a way to get audio directly,
        # but based on main.py usage, it writes to 'output_path'.
        
        # We will use a temporary directory to capture the output.
        import tempfile
        import soundfile as sf
        
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                # generate_audio signature from main.py:
                # generate_audio(model=model, text=text, voice=speaker, 
                #                instruct=base_instruct, speed=speed, output_path=temp_dir)
                
                # Note: 'language' is not explicitly passed in mlx example main.py for 'custom' mode,
                # but might be handled by voice selection or model. I'll ignore it for now if not needed,
                # or check if generate_audio accepts it. main.py doesn't show it being used in run_custom_session.
                
                generate_audio(
                    model=self.model,
                    text=text,
                    voice=voice,
                    instruct=instruct or "Normal tone",
                    speed=speed,
                    output_path=temp_dir,
                    file_prefix="audio",
                    join_audio=True
                )
                
                # Check for files
                files = os.listdir(temp_dir)
                logger.info(f"Generated files in temp_dir: {files}")
                
                output_file = None
                # Check for audio.wav (from join_audio=True)
                if "audio.wav" in files:
                    output_file = os.path.join(temp_dir, "audio.wav")
                else:
                    # Fallback: look for any wav
                    wav_files = [f for f in files if f.endswith(".wav")]
                    if wav_files:
                        output_file = os.path.join(temp_dir, wav_files[0])
                
                if not output_file or not os.path.exists(output_file):
                    raise RuntimeError(f"No audio file generated. Files found: {files}")
                
                # Read back
                data, sr = sf.read(output_file)
                logger.info(f"Successfully read audio: {len(data)} samples at {sr}Hz")
                return data, sr
                
            except Exception as e:
                logger.error(f"MLX generation failed with exception: {e}")
                import traceback
                logger.error(traceback.format_exc())
                raise RuntimeError(f"MLX generation failed: {e}")
            finally:
                # Force garbage collection if needed, though context manager handles dir cleanup
                pass

    async def generate_voice_clone(
        self,
        text: str,
        ref_audio: np.ndarray,
        ref_audio_sr: int,
        ref_text: Optional[str] = None,
        language: str = "Auto",
        x_vector_only_mode: bool = False,
        speed: float = 1.0,
    ) -> Tuple[np.ndarray, int]:
        """
        Generate speech by cloning a voice from reference audio.
        """
        if not self._ready:
            await self.initialize()

        if not self.supports_voice_cloning():
            raise RuntimeError("Voice cloning is not supported by this model.")

        import tempfile
        import soundfile as sf
        
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                # Write ref_audio to a temp file because mlx-audio's generate_audio 
                # implementation has a bug where it checks 'if ref_audio:' (boolean context)
                # which fails for mx.array. It also expects a path to check os.path.exists.
                ref_audio_path = os.path.join(temp_dir, "ref_audio.wav")
                sf.write(ref_audio_path, ref_audio, ref_audio_sr)
                
                generate_audio(
                    model=self.model,
                    text=text,
                    voice=None, # Not used for cloning
                    ref_audio=ref_audio_path,
                    ref_text=ref_text,
                    instruct=None, 
                    speed=speed,
                    output_path=temp_dir,
                    file_prefix="clone",
                    join_audio=True,
                    verbose=False
                )
                
                output_file = os.path.join(temp_dir, "clone.wav")
                if not os.path.exists(output_file):
                    files = os.listdir(temp_dir)
                    wav_files = [f for f in files if f.endswith(".wav")]
                    if wav_files:
                        output_file = os.path.join(temp_dir, wav_files[0])
                
                if not output_file or not os.path.exists(output_file):
                    raise RuntimeError("No audio file generated during cloning.")
                
                data, sr = sf.read(output_file)
                return data, sr
                
            except Exception as e:
                logger.error(f"MLX cloning failed: {e}")
                import traceback
                logger.error(traceback.format_exc())
                raise RuntimeError(f"MLX cloning failed: {e}")

    def get_backend_name(self) -> str:
        return "mlx"

    def get_model_id(self) -> str:
        return os.path.basename(self.model_path)

    def get_model_type(self) -> str:
        """Return the model type (base or customvoice)."""
        mid = self.get_model_id()
        if "Base" in mid:
            return "base"
        elif "CustomVoice" in mid:
            return "customvoice"
        return "unknown"

    def supports_voice_cloning(self) -> bool:
        """Return whether the backend supports voice cloning."""
        return self.get_model_type() == "base"

    def get_supported_voices(self) -> List[str]:
        # Base models only support custom (cloned) voices
        if self.get_model_type() == "base":
            return list(self._custom_voices.keys())

        # This could be dynamic based on model, but hardcoding provided maps is safer for now
        # if the model doesn't expose them directly via API.
        # The main.py has SPEAKER_MAP.
        all_speakers = [
            "Ryan", "Aiden", "Ethan", "Chelsie", "Serena", "Vivian", # English
            "Uncle_Fu", "Dylan", "Eric", # Chinese (Vivian, Serena overlap)
            "Ono_Anna", # Japanese
            "Sohee" # Korean
        ]
        voices = sorted(list(set(all_speakers)))
        voices.extend(self._custom_voices.keys())
        return voices

    def get_supported_languages(self) -> List[str]:
        return ["English", "Chinese", "Japanese", "Korean"]

    def is_ready(self) -> bool:
        return self._ready

    def get_device_info(self) -> Dict[str, Any]:
        return {
            "device": "mps",
            "gpu_available": True, # It's Metal
            "gpu_name": "Apple Silicon",
            "vram_total": "Shared",
            "vram_used": "Unknown"
        }
