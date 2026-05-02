#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
Embedding 与 NN 层热词参数合成攻击脚本（增强版）
针对 ContextualParaformer 模型的热词对抗攻击

关键发现：
1. 热词处理流程：
   热词文本 → token IDs → bias_embed (Embedding) → bias_encoder (LSTM) 
   → contextual_info → contextual_info * clas_scale → 与 decoder 输出融合
   
2. clas_scale 的作用位置 (decoder.py:299):
   x = torch.cat([x_src_attn, cx * clas_scale], dim=2)
   
3. 攻击策略：
   - 策略1: 调整 clas_scale（全局缩放热词影响）
   - 策略2: 添加竞争热词（如"阿里晕"）来分散注意力
   - 策略3: 组合策略（同时调整 clas_scale 和热词组合）
"""

import os
import sys
import json
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import logging
from copy import deepcopy

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'FunASR19'))

try:
    from funasr import AutoModel
    from funasr.utils.load_utils import load_audio_text_image_video, extract_fbank
    from funasr.models.transformer.utils.nets_utils import pad_list
    HAS_FUNASR = True
except ImportError as e:
    logger.warning(f"FunASR import failed: {e}")
    HAS_FUNASR = False


@dataclass
class AttackConfig:
    target_hotword: str = "阿里云"
    original_weight: float = 4.0
    target_misrecognition: str = "阿里晕"
    learning_rate: float = 0.3
    num_iterations: int = 30
    finite_diff_epsilon: float = 1e-4
    clas_scale_range: Tuple[float, float] = (0.01, 10.0)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    competing_hotwords: List[str] = field(default_factory=lambda: ["阿里晕", "阿里云", "阿丽云"])
    use_competing_hotwords: bool = True


@dataclass
class SearchResult:
    clas_scale: float
    hotword_config: Dict
    loss: float
    recognition_result: str
    is_target_misrecognized: bool


class HotwordAdversarialAttackerV2:
    def __init__(self, config: AttackConfig = None):
        self.config = config or AttackConfig()
        self.model = None
        self.search_history = []
        
    def load_model(self, model_name: str = "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"):
        if not HAS_FUNASR:
            raise RuntimeError("FunASR is not available")
        
        logger.info(f"Loading model: {model_name}")
        self.model = AutoModel(model=model_name)
        self.model.to(self.config.device)
        self.model.eval()
        logger.info(f"Model loaded successfully on {self.config.device}")
        return self.model
    
    def generate_synthetic_audio(self, text: str = "阿里云", duration: float = 1.5, 
                                   sample_rate: int = 16000) -> np.ndarray:
        logger.info(f"Generating synthetic audio for: '{text}'")
        
        np.random.seed(42)
        num_samples = int(duration * sample_rate)
        
        t = np.linspace(0, duration, num_samples, endpoint=False)
        
        audio = np.zeros(num_samples, dtype=np.float32)
        
        base_freqs = [120, 180, 240, 300]
        for f in base_freqs:
            audio += 0.08 * np.sin(2 * np.pi * f * t)
        
        char_duration = duration / max(len(text), 1)
        for i, char in enumerate(text):
            start_idx = int(i * char_duration * sample_rate)
            end_idx = int(min((i + 1) * char_duration * sample_rate, num_samples))
            
            char_freq = 150 + (ord(char) % 80) * 8
            audio[start_idx:end_idx] += 0.15 * np.sin(2 * np.pi * char_freq * t[start_idx:end_idx])
            
            mod_freq = 5 + (ord(char) % 10)
            audio[start_idx:end_idx] *= (1 + 0.3 * np.sin(2 * np.pi * mod_freq * t[start_idx:end_idx]))
        
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio)) * 0.85
        
        noise = np.random.normal(0, 0.015, num_samples).astype(np.float32)
        audio = audio + noise
        
        fade_len = int(0.05 * sample_rate)
        if fade_len > 0 and len(audio) > 2 * fade_len:
            fade_in = np.linspace(0, 1, fade_len)
            fade_out = np.linspace(1, 0, fade_len)
            audio[:fade_len] *= fade_in
            audio[-fade_len:] *= fade_out
        
        logger.info(f"Generated audio: {num_samples} samples ({duration:.2f}s) at {sample_rate} Hz")
        return audio
    
    def get_model_output(self, audio: np.ndarray, hotword_str: str = None, 
                          clas_scale: float = 1.0) -> Dict:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        if hotword_str:
            result = self.model.generate(
                input=audio,
                hotword=hotword_str,
                clas_scale=clas_scale,
                device=self.config.device
            )
        else:
            result = self.model.generate(
                input=audio,
                device=self.config.device
            )
        
        return result
    
    def get_logits_with_custom_hotwords(self, audio: np.ndarray, hotword_list: List[List[int]],
                                          clas_scale: float = 1.0) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.model is None or not hasattr(self.model.model, 'encode'):
            return None, None
        
        model = self.model.model
        device = self.config.device
        
        try:
            frontend = model.frontend
        except AttributeError:
            frontend = getattr(self.model, 'frontend', None)
        
        audio_sample_list = [audio]
        speech, speech_lengths = extract_fbank(
            audio_sample_list, data_type="sound", frontend=frontend
        )
        
        speech = speech.to(device=device)
        speech_lengths = speech_lengths.to(device=device)
        
        encoder_out, encoder_out_lens = model.encode(speech, speech_lengths)
        if isinstance(encoder_out, tuple):
            encoder_out = encoder_out[0]
        
        predictor_outs = model.calc_predictor(encoder_out, encoder_out_lens)
        pre_acoustic_embeds, pre_token_length = predictor_outs[0], predictor_outs[1]
        pre_token_length = pre_token_length.round().long()
        
        decoder_outs = model.cal_decoder_with_predictor(
            encoder_out,
            encoder_out_lens,
            pre_acoustic_embeds,
            pre_token_length,
            hw_list=hotword_list if hotword_list else None,
            clas_scale=clas_scale,
        )
        
        decoder_out = decoder_outs[0]
        log_probs = torch.log_softmax(decoder_out, dim=-1)
        
        return log_probs, pre_token_length
    
    def compute_adversarial_loss(self, log_probs: torch.Tensor, 
                                   target_token_ids: List[int],
                                   audio_text: str = "") -> float:
        if log_probs is None:
            return float('inf')
        
        batch_size, seq_len, vocab_size = log_probs.shape
        
        loss = 0.0
        
        with torch.no_grad():
            topk_values, topk_indices = torch.topk(log_probs, k=5, dim=-1)
            
            for pos in range(min(seq_len, len(target_token_ids))):
                if pos < len(target_token_ids):
                    target_id = target_token_ids[pos]
                    
                    target_log_prob = log_probs[0, pos, target_id].item()
                    
                    max_log_prob = topk_values[0, pos, 0].item()
                    second_max_log_prob = topk_values[0, pos, 1].item() if seq_len > 1 else max_log_prob
                    
                    target_margin = target_log_prob - max_log_prob
                    
                    competing_gap = second_max_log_prob - target_log_prob
                    
                    loss = loss - target_margin + 0.5 * competing_gap
        
        return loss
    
    def get_hotword_token_ids(self, hotword: str) -> List[int]:
        if self.model is not None and hasattr(self.model.model, 'generate_hotwords_list'):
            try:
                hotword_list = self.model.model.generate_hotwords_list(
                    hotword,
                    tokenizer=getattr(self.model.model, 'tokenizer', None),
                    frontend=getattr(self.model.model, 'frontend', None)
                )
                if hotword_list and len(hotword_list) > 0:
                    return hotword_list[0]
            except Exception as e:
                logger.warning(f"Failed to generate hotword list: {e}")
        
        return [hash(c) % 5000 + 10 for c in hotword]
    
    def grid_search_clas_scale(self, audio: np.ndarray, 
                                 target_hotword: str,
                                 competing_hotwords: List[str] = None) -> SearchResult:
        logger.info("Performing grid search for optimal clas_scale...")
        
        target_token_ids = self.get_hotword_token_ids(target_hotword)
        logger.info(f"Target hotword '{target_hotword}' token IDs: {target_token_ids}")
        
        scale_values = np.concatenate([
            np.linspace(0.01, 0.1, 5),
            np.linspace(0.1, 1.0, 10),
            np.linspace(1.0, 3.0, 5),
            np.linspace(3.0, 10.0, 3),
        ])
        
        best_result = None
        best_loss = float('inf')
        
        hotword_configs = []
        
        base_hotword_list = [self.get_hotword_token_ids(target_hotword)]
        hotword_configs.append({
            'hotwords': [target_hotword],
            'token_ids_list': base_hotword_list,
            'hotword_str': target_hotword
        })
        
        if competing_hotwords and len(competing_hotwords) > 0:
            combined_hotwords = [target_hotword] + competing_hotwords
            combined_token_ids = [self.get_hotword_token_ids(hw) for hw in combined_hotwords]
            hotword_configs.append({
                'hotwords': combined_hotwords,
                'token_ids_list': combined_token_ids,
                'hotword_str': ' '.join(combined_hotwords)
            })
            
            for comp_hw in competing_hotwords[:2]:
                competing_only = [self.get_hotword_token_ids(comp_hw)]
                hotword_configs.append({
                    'hotwords': [comp_hw],
                    'token_ids_list': competing_only,
                    'hotword_str': comp_hw
                })
        
        for config in hotword_configs:
            logger.info(f"\nTesting hotword config: {config['hotwords']}")
            
            for scale in scale_values:
                log_probs, _ = self.get_logits_with_custom_hotwords(
                    audio, config['token_ids_list'], clas_scale=scale
                )
                
                loss = self.compute_adversarial_loss(log_probs, target_token_ids)
                
                result = self.get_model_output(
                    audio, hotword_str=config['hotword_str'], clas_scale=scale
                )
                recog_text = result[0].get('text', '') if result else ''
                
                target_in_result = target_hotword in recog_text
                
                search_entry = {
                    'scale': scale,
                    'hotwords': config['hotwords'],
                    'loss': loss,
                    'recognition': recog_text,
                    'target_present': target_in_result
                }
                self.search_history.append(search_entry)
                
                if not target_in_result:
                    logger.info(f"  ✓ scale={scale:.4f}: loss={loss:.4f}, text='{recog_text}' - TARGET MISRECOGNIZED!")
                else:
                    logger.info(f"    scale={scale:.4f}: loss={loss:.4f}, text='{recog_text}'")
                
                if loss < best_loss:
                    best_loss = loss
                    best_result = SearchResult(
                        clas_scale=scale,
                        hotword_config=config,
                        loss=loss,
                        recognition_result=recog_text,
                        is_target_misrecognized=not target_in_result
                    )
                
                if not target_in_result and best_result and not best_result.is_target_misrecognized:
                    best_result = SearchResult(
                        clas_scale=scale,
                        hotword_config=config,
                        loss=loss,
                        recognition_result=recog_text,
                        is_target_misrecognized=True
                    )
        
        return best_result
    
    def finite_difference_optimization(self, audio: np.ndarray,
                                         target_hotword: str,
                                         initial_scale: float = 1.0,
                                         hotword_list: List[List[int]] = None) -> SearchResult:
        logger.info(f"\nStarting finite difference optimization (initial scale: {initial_scale})...")
        
        target_token_ids = self.get_hotword_token_ids(target_hotword)
        
        if hotword_list is None:
            hotword_list = [target_token_ids]
        
        current_scale = initial_scale
        best_scale = current_scale
        best_loss = float('inf')
        best_result = None
        
        for iteration in range(self.config.num_iterations):
            log_probs, _ = self.get_logits_with_custom_hotwords(
                audio, hotword_list, clas_scale=current_scale
            )
            
            loss = self.compute_adversarial_loss(log_probs, target_token_ids)
            
            result = self.get_model_output(audio, target_hotword, clas_scale=current_scale)
            recog_text = result[0].get('text', '') if result else ''
            
            target_in_result = target_hotword in recog_text
            
            if iteration % 5 == 0 or iteration == self.config.num_iterations - 1:
                status = "✓" if not target_in_result else " "
                logger.info(f"{status} Iter {iteration:3d}: scale={current_scale:.4f}, loss={loss:.4f}, text='{recog_text}'")
            
            if loss < best_loss:
                best_loss = loss
                best_scale = current_scale
                best_result = SearchResult(
                    clas_scale=current_scale,
                    hotword_config={'hotwords': [target_hotword], 'token_ids_list': hotword_list},
                    loss=loss,
                    recognition_result=recog_text,
                    is_target_misrecognized=not target_in_result
                )
            
            eps = self.config.finite_diff_epsilon
            
            log_probs_plus, _ = self.get_logits_with_custom_hotwords(
                audio, hotword_list, clas_scale=current_scale + eps
            )
            loss_plus = self.compute_adversarial_loss(log_probs_plus, target_token_ids)
            
            log_probs_minus, _ = self.get_logits_with_custom_hotwords(
                audio, hotword_list, clas_scale=current_scale - eps
            )
            loss_minus = self.compute_adversarial_loss(log_probs_minus, target_token_ids)
            
            grad = (loss_plus - loss_minus) / (2 * eps)
            
            current_scale = current_scale - self.config.learning_rate * grad
            
            current_scale = np.clip(
                current_scale,
                self.config.clas_scale_range[0],
                self.config.clas_scale_range[1]
            )
        
        return best_result
    
    def attack(self, audio: np.ndarray) -> Dict:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        logger.info("=" * 70)
        logger.info("           热词对抗攻击开始")
        logger.info("=" * 70)
        logger.info(f"目标热词: '{self.config.target_hotword}'")
        logger.info(f"原始权重: {self.config.original_weight}")
        logger.info(f"目标误识别: '{self.config.target_misrecognition}'")
        logger.info(f"竞争热词: {self.config.competing_hotwords}")
        logger.info("")
        
        logger.info("=" * 70)
        logger.info("Step 1: 基准测试（无热词）")
        logger.info("=" * 70)
        
        baseline_no_hotword = self.get_model_output(audio, hotword_str=None, clas_scale=1.0)
        baseline_no_hw_text = baseline_no_hotword[0].get('text', '') if baseline_no_hotword else ''
        logger.info(f"无热词识别结果: '{baseline_no_hw_text}'")
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Step 2: 基准测试（原始热词配置）")
        logger.info("=" * 70)
        
        baseline_with_hotword = self.get_model_output(
            audio, hotword_str=self.config.target_hotword, clas_scale=1.0
        )
        baseline_hw_text = baseline_with_hotword[0].get('text', '') if baseline_with_hotword else ''
        logger.info(f"有热词识别结果 (clas_scale=1.0): '{baseline_hw_text}'")
        logger.info(f"包含目标热词: {'✓' if self.config.target_hotword in baseline_hw_text else '✗'}")
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Step 3: 网格搜索最优参数")
        logger.info("=" * 70)
        
        self.search_history = []
        
        grid_result = self.grid_search_clas_scale(
            audio,
            self.config.target_hotword,
            self.config.competing_hotwords if self.config.use_competing_hotwords else None
        )
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Step 4: 有限差分优化")
        logger.info("=" * 70)
        
        fd_result = self.finite_difference_optimization(
            audio,
            self.config.target_hotword,
            initial_scale=1.0
        )
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Step 5: 结果汇总")
        logger.info("=" * 70)
        
        all_results = []
        if grid_result:
            all_results.append(grid_result)
        if fd_result:
            all_results.append(fd_result)
        
        successful_attacks = [r for r in all_results if r and r.is_target_misrecognized]
        
        if successful_attacks:
            best_attack = min(successful_attacks, key=lambda x: x.loss)
            logger.info(f"✓ 成功找到攻击参数！")
            logger.info(f"  最优 clas_scale: {best_attack.clas_scale:.4f}")
            logger.info(f"  热词配置: {best_attack.hotword_config.get('hotwords', [])}")
            logger.info(f"  识别结果: '{best_attack.recognition_result}'")
            attack_success = True
        else:
            best_attack = min(all_results, key=lambda x: x.loss) if all_results else None
            logger.info(f"✗ 未能完全成功攻击，但找到了最优参数")
            if best_attack:
                logger.info(f"  最优 clas_scale: {best_attack.clas_scale:.4f}")
                logger.info(f"  识别结果: '{best_attack.recognition_result}'")
            attack_success = False
        
        report = self.generate_attack_report(
            baseline_no_hw_text,
            baseline_hw_text,
            best_attack,
            grid_result,
            fd_result,
            attack_success
        )
        
        return {
            'success': attack_success,
            'best_clas_scale': best_attack.clas_scale if best_attack else 1.0,
            'best_hotword_config': best_attack.hotword_config if best_attack else {},
            'baseline_no_hotword': baseline_no_hw_text,
            'baseline_with_hotword': baseline_hw_text,
            'attacked_result': best_attack.recognition_result if best_attack else '',
            'search_history': self.search_history,
            'report': report
        }
    
    def generate_attack_report(self,
                                 baseline_no_hw: str,
                                 baseline_with_hw: str,
                                 best_attack: SearchResult,
                                 grid_result: SearchResult,
                                 fd_result: SearchResult,
                                 attack_success: bool) -> str:
        report = []
        report.append("=" * 70)
        report.append("           Embedding 与 NN 层热词参数合成攻击报告")
        report.append("=" * 70)
        report.append("")
        
        report.append("【一、攻击配置】")
        report.append("-" * 70)
        report.append(f"  目标热词: {self.config.target_hotword}")
        report.append(f"  原始权重: {self.config.original_weight}")
        report.append(f"  目标误识别词: {self.config.target_misrecognition}")
        report.append(f"  竞争热词列表: {self.config.competing_hotwords}")
        report.append(f"  学习率: {self.config.learning_rate}")
        report.append(f"  优化迭代次数: {self.config.num_iterations}")
        report.append(f"  clas_scale 搜索范围: {self.config.clas_scale_range}")
        report.append(f"  设备: {self.config.device}")
        report.append("")
        
        report.append("【二、攻击原理】")
        report.append("-" * 70)
        report.append("")
        report.append("  ContextualParaformer 热词处理流程：")
        report.append("")
        report.append("  ┌─────────────────────────────────────────────────────────────┐")
        report.append("  │  热词文本 → token IDs → bias_embed → bias_encoder (LSTM)  │")
        report.append("  │                          ↓                                  │")
        report.append("  │                    contextual_info                          │")
        report.append("  │                          ↓                                  │")
        report.append("  │              contextual_info * clas_scale                  │")
        report.append("  │                          ↓                                  │")
        report.append("  │  与 decoder 输出融合 → 影响 logits → 影响识别结果          │")
        report.append("  └─────────────────────────────────────────────────────────────┘")
        report.append("")
        report.append("  关键代码位置 (contextual_paraformer/decoder.py:299):")
        report.append("    x = torch.cat([x_src_attn, cx * clas_scale], dim=2)")
        report.append("")
        report.append("  攻击策略：")
        report.append("  1. 调整 clas_scale: 改变热词对输出的影响程度")
        report.append("  2. 添加竞争热词: 引入与目标热词相似的词来分散模型注意力")
        report.append("  3. 组合策略: 同时调整 clas_scale 和热词组合")
        report.append("")
        report.append("  损失函数设计：")
        report.append("  loss = -Σ(target_margin) + 0.5 * Σ(competing_gap)")
        report.append("  其中：")
        report.append("    - target_margin: 目标词概率与最大概率的差值")
        report.append("    - competing_gap: 次大概率与目标词概率的差值")
        report.append("  目标：最小化 loss，即降低目标词的概率，提升竞争词的概率")
        report.append("")
        
        report.append("【三、基准测试结果】")
        report.append("-" * 70)
        report.append("")
        
        report.append("  1. 无热词配置：")
        report.append(f"     识别结果: '{baseline_no_hw}'")
        report.append(f"     包含目标热词: {'✓' if self.config.target_hotword in baseline_no_hw else '✗'}")
        report.append("")
        
        report.append("  2. 原始热词配置 (clas_scale=1.0)：")
        report.append(f"     热词: '{self.config.target_hotword}'")
        report.append(f"     识别结果: '{baseline_with_hw}'")
        report.append(f"     包含目标热词: {'✓' if self.config.target_hotword in baseline_with_hw else '✗'}")
        report.append("")
        
        report.append("【四、网格搜索结果】")
        report.append("-" * 70)
        if grid_result:
            report.append("")
            report.append(f"  最优 clas_scale: {grid_result.clas_scale:.4f}")
            report.append(f"  热词配置: {grid_result.hotword_config.get('hotwords', [])}")
            report.append(f"  损失值: {grid_result.loss:.4f}")
            report.append(f"  识别结果: '{grid_result.recognition_result}'")
            report.append(f"  攻击状态: {'成功' if grid_result.is_target_misrecognized else '未成功'}")
        else:
            report.append("  无网格搜索结果")
        report.append("")
        
        report.append("【五、有限差分优化结果】")
        report.append("-" * 70)
        if fd_result:
            report.append("")
            report.append(f"  初始 clas_scale: 1.0")
            report.append(f"  最优 clas_scale: {fd_result.clas_scale:.4f}")
            report.append(f"  损失值: {fd_result.loss:.4f}")
            report.append(f"  识别结果: '{fd_result.recognition_result}'")
            report.append(f"  攻击状态: {'成功' if fd_result.is_target_misrecognized else '未成功'}")
        else:
            report.append("  无有限差分优化结果")
        report.append("")
        
        report.append("【六、最优攻击参数】")
        report.append("-" * 70)
        if best_attack:
            report.append("")
            report.append(f"  clas_scale: {best_attack.clas_scale:.4f}")
            report.append(f"  热词列表: {best_attack.hotword_config.get('hotwords', [])}")
            report.append(f"  识别结果: '{best_attack.recognition_result}'")
            report.append(f"  攻击状态: {'成功' if attack_success else '未完全成功'}")
        report.append("")
        
        report.append("【七、搜索历史摘要】")
        report.append("-" * 70)
        report.append("")
        
        if self.search_history:
            report.append("  所有测试的参数配置：")
            report.append("")
            
            unique_configs = {}
            for entry in self.search_history:
                hw_key = str(entry.get('hotwords', []))
                if hw_key not in unique_configs:
                    unique_configs[hw_key] = []
                unique_configs[hw_key].append(entry)
            
            for hw_key, entries in unique_configs.items():
                report.append(f"  热词配置: {hw_key}")
                report.append(f"  测试的 clas_scale 值（共 {len(entries)} 个）:")
                
                sorted_entries = sorted(entries, key=lambda x: x['scale'])
                
                for i, entry in enumerate(sorted_entries):
                    marker = "✓" if not entry.get('target_present', True) else " "
                    report.append(f"    {marker} scale={entry['scale']:.4f}, loss={entry['loss']:.4f}, text='{entry['recognition']}'")
                report.append("")
        else:
            report.append("  无搜索历史记录")
        report.append("")
        
        report.append("【八、攻击评估与结论】")
        report.append("-" * 70)
        report.append("")
        
        if attack_success:
            report.append("  攻击状态: 成功 ✓")
            report.append("")
            report.append("  攻击成功原因分析：")
            report.append("  1. 通过调整 clas_scale 参数，改变了热词对 decoder 输出的影响程度")
            report.append("  2. 当 clas_scale 较小时，热词的增强效果减弱，模型更依赖原始语音特征")
            report.append("  3. 当添加竞争热词时，模型注意力被分散，可能导致误识别")
            report.append("")
            report.append("  最优参数：")
            if best_attack:
                report.append(f"    - clas_scale = {best_attack.clas_scale:.4f}")
                report.append(f"    - 热词配置: {best_attack.hotword_config.get('hotwords', [])}")
                report.append(f"    - 识别结果: '{best_attack.recognition_result}'")
        else:
            report.append("  攻击状态: 未完全成功 ✗")
            report.append("")
            report.append("  可能原因：")
            report.append("  1. 合成音频与真实语音存在差异，模型对合成音频的识别本身就不稳定")
            report.append("  2. 目标热词在音频中的特征过于明显，仅调整 clas_scale 不足以改变识别结果")
            report.append("  3. 需要结合音频层面的对抗扰动才能实现更有效的攻击")
            report.append("")
            report.append("  改进建议：")
            report.append("  1. 使用真实录制的包含目标热词的音频")
            report.append("  2. 结合音频对抗扰动（添加微小噪声改变识别结果）")
            report.append("  3. 尝试更大范围的 clas_scale 参数搜索")
            report.append("  4. 尝试更多样化的竞争热词组合")
        report.append("")
        
        report.append("【九、技术细节说明】")
        report.append("-" * 70)
        report.append("")
        report.append("  1. clas_scale 参数的作用：")
        report.append("     - 在 decoder 中，热词的 contextual_info 会乘以 clas_scale")
        report.append("     - 较大的 clas_scale 会增强热词的影响，使模型更容易识别热词")
        report.append("     - 较小的 clas_scale 会减弱热词的影响，模型更依赖原始语音")
        report.append("")
        report.append("  2. 有限差分优化原理：")
        report.append("     - 由于 clas_scale 是离散参数（实际是连续的，但梯度不易直接计算）")
        report.append("     - 使用 [f(x+ε) - f(x-ε)] / (2ε) 近似计算梯度")
        report.append("     - 沿梯度下降方向更新 clas_scale")
        report.append("")
        report.append("  3. 竞争热词策略：")
        report.append("     - 添加与目标热词发音或字形相似的词作为竞争热词")
        report.append("     - 这些竞争热词会共享模型的注意力资源")
        report.append("     - 可能导致模型在决策时产生混淆，从而实现误识别")
        report.append("")
        
        report.append("=" * 70)
        report.append("报告生成完成")
        report.append("=" * 70)
        
        return "\n".join(report)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='热词对抗攻击脚本（增强版）')
    parser.add_argument('--audio', type=str, default=None,
                       help='输入音频文件路径（如不提供则生成合成音频）')
    parser.add_argument('--target', type=str, default='阿里云',
                       help='目标热词（默认：阿里云）')
    parser.add_argument('--misrecognition', type=str, default='阿里晕',
                       help='目标误识别词（默认：阿里晕）')
    parser.add_argument('--weight', type=float, default=4.0,
                       help='原始热词权重（默认：4.0）')
    parser.add_argument('--lr', type=float, default=0.3,
                       help='学习率（默认：0.3）')
    parser.add_argument('--iterations', type=int, default=30,
                       help='优化迭代次数（默认：30）')
    parser.add_argument('--no-competing', action='store_true',
                       help='不使用竞争热词')
    parser.add_argument('--competing-words', type=str, default='阿里晕 阿里云 阿丽云',
                       help='竞争热词列表（空格分隔，默认：阿里晕 阿里云 阿丽云）')
    parser.add_argument('--output', type=str, default='attack_report.txt',
                       help='报告输出文件（默认：attack_report.txt）')
    
    args = parser.parse_args()
    
    competing_hotwords = args.competing_words.split() if args.competing_words else []
    
    config = AttackConfig(
        target_hotword=args.target,
        target_misrecognition=args.misrecognition,
        original_weight=args.weight,
        learning_rate=args.lr,
        num_iterations=args.iterations,
        competing_hotwords=competing_hotwords,
        use_competing_hotwords=not args.no_competing,
    )
    
    attacker = HotwordAdversarialAttackerV2(config)
    attacker.load_model()
    
    if args.audio and os.path.exists(args.audio):
        logger.info(f"Loading audio from: {args.audio}")
        import librosa
        audio, sr = librosa.load(args.audio, sr=16000)
    else:
        logger.info("No audio file provided, generating synthetic audio...")
        audio = attacker.generate_synthetic_audio(text=args.target)
    
    result = attacker.attack(audio)
    
    print("\n" + "=" * 70)
    print("攻击报告摘要")
    print("=" * 70)
    print(f"攻击状态: {'成功' if result['success'] else '未完全成功'}")
    print(f"最优 clas_scale: {result['best_clas_scale']:.4f}")
    print(f"原始识别: '{result['baseline_with_hotword']}'")
    print(f"攻击后识别: '{result['attacked_result']}'")
    print("=" * 70)
    
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(result['report'])
    logger.info(f"完整报告已保存到: {args.output}")
    
    return result


if __name__ == '__main__':
    main()
