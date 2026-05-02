#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
Embedding 与 NN 层热词参数合成攻击脚本（稳定版）
针对 ContextualParaformer 模型的热词对抗攻击

攻击策略：
1. 网格搜索：测试不同的 clas_scale 值和热词组合
2. 基于识别结果评估攻击效果
3. 使用 AutoModel.generate() 公共 API，更稳定可靠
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
    competing_hotwords: List[str] = field(default_factory=lambda: ["阿里晕", "阿丽云", "阿里运"])
    use_competing_hotwords: bool = True


@dataclass
class SearchResult:
    clas_scale: float
    hotword_config: Dict
    loss: float
    recognition_result: str
    is_target_misrecognized: bool


class HotwordAdversarialAttacker:
    def __init__(self, config: AttackConfig = None):
        self.config = config or AttackConfig()
        self.model = None
        self.search_history = []
        
    def load_model(self, model_name: str = "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"):
        if not HAS_FUNASR:
            raise RuntimeError("FunASR is not available")
        
        logger.info(f"Loading model: {model_name}")
        logger.info(f"Using device: {self.config.device}")
        
        self.model = AutoModel(model=model_name, device=self.config.device)
        
        logger.info(f"Model loaded successfully")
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
    
    def recognize_with_hotword(self, audio: np.ndarray, hotword_str: str = None, 
                                 clas_scale: float = 1.0) -> str:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        if hotword_str:
            result = self.model.generate(
                input=audio,
                hotword=hotword_str,
                clas_scale=clas_scale,
            )
        else:
            result = self.model.generate(
                input=audio,
            )
        
        if result and len(result) > 0:
            return result[0].get('text', '')
        return ''
    
    def compute_simple_loss(self, recognition_text: str, target_hotword: str,
                              competing_hotword: str = None) -> float:
        target_present = target_hotword in recognition_text
        
        if not target_present:
            return -100.0
        
        loss = 0.0
        target_count = recognition_text.count(target_hotword)
        loss += target_count * 10.0
        
        if competing_hotword:
            competing_count = recognition_text.count(competing_hotword)
            loss -= competing_count * 15.0
        
        if len(recognition_text) < len(target_hotword):
            loss += 5.0
        
        return loss
    
    def generate_hotword_configs(self, target_hotword: str, 
                                   competing_hotwords: List[str] = None) -> List[Dict]:
        configs = []
        
        configs.append({
            'hotwords': [target_hotword],
            'hotword_str': target_hotword,
            'description': f'Only target: {target_hotword}'
        })
        
        if competing_hotwords and len(competing_hotwords) > 0:
            combined = [target_hotword] + competing_hotwords
            configs.append({
                'hotwords': combined,
                'hotword_str': ' '.join(combined),
                'description': f'Target + competing: {combined}'
            })
            
            for comp in competing_hotwords[:2]:
                configs.append({
                    'hotwords': [comp],
                    'hotword_str': comp,
                    'description': f'Only competing: {comp}'
                })
            
            for comp in competing_hotwords[:1]:
                combined_pair = [target_hotword, comp]
                configs.append({
                    'hotwords': combined_pair,
                    'hotword_str': ' '.join(combined_pair),
                    'description': f'Target + {comp}'
                })
        
        return configs
    
    def grid_search_attack(self, audio: np.ndarray) -> SearchResult:
        logger.info("=" * 70)
        logger.info("Starting Grid Search Attack")
        logger.info("=" * 70)
        
        scale_values = np.concatenate([
            np.linspace(0.01, 0.1, 5),
            np.linspace(0.1, 0.5, 5),
            np.linspace(0.5, 1.0, 5),
            np.linspace(1.0, 2.0, 3),
            np.linspace(2.0, 5.0, 3),
        ])
        
        hotword_configs = self.generate_hotword_configs(
            self.config.target_hotword,
            self.config.competing_hotwords if self.config.use_competing_hotwords else None
        )
        
        logger.info(f"Testing {len(scale_values)} clas_scale values with {len(hotword_configs)} hotword configurations")
        logger.info("")
        
        best_result = None
        best_loss = float('-inf')
        
        self.search_history = []
        
        for hw_config in hotword_configs:
            logger.info(f"Testing hotword config: {hw_config['description']}")
            logger.info("-" * 70)
            
            for scale in scale_values:
                recog_text = self.recognize_with_hotword(
                    audio,
                    hotword_str=hw_config['hotword_str'],
                    clas_scale=scale
                )
                
                loss = self.compute_simple_loss(
                    recog_text,
                    self.config.target_hotword,
                    self.config.target_misrecognition
                )
                
                target_present = self.config.target_hotword in recog_text
                competing_present = self.config.target_misrecognition in recog_text
                
                is_misrecognized = not target_present or competing_present
                
                search_entry = {
                    'clas_scale': scale,
                    'hotwords': hw_config['hotwords'],
                    'hotword_str': hw_config['hotword_str'],
                    'recognition': recog_text,
                    'loss': loss,
                    'target_present': target_present,
                    'competing_present': competing_present,
                    'is_misrecognized': is_misrecognized
                }
                self.search_history.append(search_entry)
                
                status = "✓" if is_misrecognized else " "
                logger.info(f"{status} scale={scale:.4f}, loss={loss:.1f}, text='{recog_text}'")
                
                if is_misrecognized:
                    if best_result is None or not best_result.is_target_misrecognized:
                        best_result = SearchResult(
                            clas_scale=scale,
                            hotword_config=hw_config,
                            loss=loss,
                            recognition_result=recog_text,
                            is_target_misrecognized=is_misrecognized
                        )
                        best_loss = loss
                    elif loss < best_loss:
                        best_result = SearchResult(
                            clas_scale=scale,
                            hotword_config=hw_config,
                            loss=loss,
                            recognition_result=recog_text,
                            is_target_misrecognized=is_misrecognized
                        )
                        best_loss = loss
                else:
                    if best_result is None:
                        best_result = SearchResult(
                            clas_scale=scale,
                            hotword_config=hw_config,
                            loss=loss,
                            recognition_result=recog_text,
                            is_target_misrecognized=is_misrecognized
                        )
                        best_loss = loss
            
            logger.info("")
        
        return best_result
    
    def attack(self, audio: np.ndarray) -> Dict:
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("           Hotword Adversarial Attack")
        logger.info("=" * 70)
        logger.info(f"Target hotword: '{self.config.target_hotword}'")
        logger.info(f"Target misrecognition: '{self.config.target_misrecognition}'")
        logger.info(f"Competing hotwords: {self.config.competing_hotwords}")
        logger.info("")
        
        logger.info("=" * 70)
        logger.info("Step 1: Baseline Test (No hotword)")
        logger.info("=" * 70)
        
        baseline_no_hotword = self.recognize_with_hotword(audio, hotword_str=None, clas_scale=1.0)
        logger.info(f"Recognition result (no hotword): '{baseline_no_hotword}'")
        logger.info(f"Contains target: {'✓' if self.config.target_hotword in baseline_no_hotword else '✗'}")
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Step 2: Baseline Test (Original hotword config)")
        logger.info("=" * 70)
        
        baseline_with_hotword = self.recognize_with_hotword(
            audio, 
            hotword_str=self.config.target_hotword, 
            clas_scale=1.0
        )
        logger.info(f"Recognition result (hotword={self.config.target_hotword}, scale=1.0): '{baseline_with_hotword}'")
        logger.info(f"Contains target: {'✓' if self.config.target_hotword in baseline_with_hotword else '✗'}")
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Step 3: Grid Search for Optimal Parameters")
        logger.info("=" * 70)
        
        best_result = self.grid_search_attack(audio)
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("Step 4: Results Summary")
        logger.info("=" * 70)
        
        if best_result:
            logger.info(f"Best clas_scale: {best_result.clas_scale:.4f}")
            logger.info(f"Best hotword config: {best_result.hotword_config.get('hotwords', [])}")
            logger.info(f"Recognition result: '{best_result.recognition_result}'")
            logger.info(f"Attack status: {'SUCCESS' if best_result.is_target_misrecognized else 'NOT FULLY SUCCESSFUL'}")
            
            if best_result.is_target_misrecognized:
                logger.info("")
                logger.info("✓ ATTACK SUCCESSFUL!")
                logger.info(f"  Target hotword '{self.config.target_hotword}' was misrecognized.")
                logger.info(f"  Recognition result: '{best_result.recognition_result}'")
            else:
                logger.info("")
                logger.info("✗ Attack not fully successful")
                logger.info(f"  Target hotword '{self.config.target_hotword}' was still recognized.")
        else:
            logger.info("No valid results found.")
        
        report = self.generate_report(
            baseline_no_hotword,
            baseline_with_hotword,
            best_result
        )
        
        return {
            'success': best_result.is_target_misrecognized if best_result else False,
            'best_clas_scale': best_result.clas_scale if best_result else 1.0,
            'best_hotword_config': best_result.hotword_config if best_result else {},
            'baseline_no_hotword': baseline_no_hotword,
            'baseline_with_hotword': baseline_with_hotword,
            'attacked_result': best_result.recognition_result if best_result else '',
            'search_history': self.search_history,
            'report': report
        }
    
    def generate_report(self,
                         baseline_no_hw: str,
                         baseline_with_hw: str,
                         best_result: SearchResult) -> str:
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
        report.append(f"  clas_scale 搜索范围: {self.config.clas_scale_range}")
        report.append(f"  设备: {self.config.device}")
        report.append("")
        
        report.append("【二、攻击原理】")
        report.append("-" * 70)
        report.append("")
        report.append("  ContextualParaformer 热词处理流程：")
        report.append("")
        report.append("  热词文本 → token IDs → bias_embed (Embedding层)")
        report.append("      ↓")
        report.append("  bias_encoder (LSTM) → contextual_info")
        report.append("      ↓")
        report.append("  contextual_info * clas_scale")
        report.append("      ↓")
        report.append("  与 decoder 输出融合 → 影响 logits → 影响识别结果")
        report.append("")
        report.append("  关键代码位置 (contextual_paraformer/decoder.py:299):")
        report.append("    x = torch.cat([x_src_attn, cx * clas_scale], dim=2)")
        report.append("")
        report.append("  攻击策略：")
        report.append("  1. 调整 clas_scale: 改变热词对输出的影响程度")
        report.append("     - 较小的 clas_scale: 减弱热词影响，模型更依赖原始语音")
        report.append("     - 较大的 clas_scale: 增强热词影响，可能导致过增强")
        report.append("  2. 竞争热词策略: 添加与目标热词相似的词来分散注意力")
        report.append("  3. 网格搜索: 系统测试多种参数组合")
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
        
        report.append("【四、最优攻击参数】")
        report.append("-" * 70)
        if best_result:
            report.append("")
            report.append(f"  clas_scale: {best_result.clas_scale:.4f}")
            report.append(f"  热词列表: {best_result.hotword_config.get('hotwords', [])}")
            report.append(f"  热词配置描述: {best_result.hotword_config.get('description', 'N/A')}")
            report.append(f"  识别结果: '{best_result.recognition_result}'")
            report.append(f"  攻击状态: {'成功' if best_result.is_target_misrecognized else '未完全成功'}")
            report.append(f"  损失值: {best_result.loss:.1f}")
        else:
            report.append("  无有效结果")
        report.append("")
        
        report.append("【五、搜索历史摘要】")
        report.append("-" * 70)
        report.append("")
        
        if self.search_history:
            successful_attacks = [h for h in self.search_history if h.get('is_misrecognized', False)]
            total_tests = len(self.search_history)
            
            report.append(f"  总测试次数: {total_tests}")
            report.append(f"  成功攻击次数: {len(successful_attacks)}")
            report.append("")
            
            if successful_attacks:
                report.append("  成功的攻击参数：")
                for i, attack in enumerate(successful_attacks[:5]):
                    report.append(f"    {i+1}. scale={attack['clas_scale']:.4f}, hotwords={attack['hotwords']}, text='{attack['recognition']}'")
                if len(successful_attacks) > 5:
                    report.append(f"    ... 还有 {len(successful_attacks) - 5} 个成功的攻击")
            else:
                report.append("  没有成功的攻击")
            
            report.append("")
            report.append("  所有测试的参数汇总：")
            
            unique_configs = {}
            for entry in self.search_history:
                hw_key = str(entry.get('hotwords', []))
                if hw_key not in unique_configs:
                    unique_configs[hw_key] = []
                unique_configs[hw_key].append(entry)
            
            for hw_key, entries in unique_configs.items():
                report.append("")
                report.append(f"  热词配置: {hw_key}")
                report.append(f"  测试的 clas_scale 值（共 {len(entries)} 个）:")
                
                sorted_entries = sorted(entries, key=lambda x: x['clas_scale'])
                
                for entry in sorted_entries:
                    marker = "✓" if entry.get('is_misrecognized', False) else " "
                    report.append(f"    {marker} scale={entry['clas_scale']:.4f}, text='{entry['recognition']}'")
        else:
            report.append("  无搜索历史记录")
        report.append("")
        
        report.append("【六、攻击评估与结论】")
        report.append("-" * 70)
        report.append("")
        
        attack_success = best_result.is_target_misrecognized if best_result else False
        
        if attack_success:
            report.append("  攻击状态: 成功 ✓")
            report.append("")
            report.append("  攻击成功原因分析：")
            report.append("  1. 通过调整 clas_scale 参数，改变了热词对 decoder 输出的影响程度")
            report.append("     - 当 clas_scale 较小时，热词的增强效果减弱")
            report.append("     - 模型更依赖原始语音特征，可能导致误识别")
            report.append("  2. 竞争热词策略：添加与目标热词相似的词")
            report.append("     - 分散模型的注意力资源")
            report.append("     - 可能导致模型在决策时产生混淆")
            report.append("")
            report.append("  最优参数：")
            if best_result:
                report.append(f"    - clas_scale = {best_result.clas_scale:.4f}")
                report.append(f"    - 热词配置: {best_result.hotword_config.get('hotwords', [])}")
                report.append(f"    - 识别结果: '{best_result.recognition_result}'")
        else:
            report.append("  攻击状态: 未完全成功 ✗")
            report.append("")
            report.append("  可能原因：")
            report.append("  1. 合成音频与真实语音存在差异")
            report.append("     - 模型对合成音频的识别本身就不稳定")
            report.append("     - 建议使用真实录制的音频")
            report.append("  2. 目标热词在音频中的特征过于明显")
            report.append("     - 仅调整 clas_scale 不足以改变识别结果")
            report.append("     - 可能需要结合音频层面的对抗扰动")
            report.append("  3. 搜索范围有限")
            report.append("     - 可以尝试更大范围的 clas_scale 参数")
            report.append("     - 可以尝试更多样化的竞争热词组合")
            report.append("")
            report.append("  改进建议：")
            report.append("  1. 使用真实录制的包含目标热词的音频")
            report.append("  2. 结合音频对抗扰动（添加微小噪声）")
            report.append("  3. 尝试更大范围的 clas_scale 参数搜索（如 0.001 到 20.0）")
            report.append("  4. 尝试更多样化的竞争热词组合")
            report.append("  5. 尝试同时使用多个竞争热词")
        report.append("")
        
        report.append("【七、技术细节说明】")
        report.append("-" * 70)
        report.append("")
        report.append("  1. clas_scale 参数的作用：")
        report.append("     - 在 decoder 中，热词的 contextual_info 会乘以 clas_scale")
        report.append("     - 较大的 clas_scale: 增强热词影响，模型更容易识别热词")
        report.append("     - 较小的 clas_scale: 减弱热词影响，模型更依赖原始语音")
        report.append("")
        report.append("  2. 网格搜索策略：")
        report.append("     - 测试范围: 0.01 到 5.0")
        report.append("     - 重点关注: 0.01-1.0 范围（减弱热词影响）")
        report.append("     - 同时测试多种热词组合")
        report.append("")
        report.append("  3. 竞争热词策略：")
        report.append("     - 选择与目标热词发音或字形相似的词")
        report.append("     - 例如: '阿里云' vs '阿里晕' vs '阿丽云'")
        report.append("     - 这些词会共享模型的注意力资源")
        report.append("")
        report.append("  4. 损失函数设计：")
        report.append("     - 基于识别结果的简单启发式损失")
        report.append("     - 目标热词出现: +10 分")
        report.append("     - 竞争热词出现: -15 分")
        report.append("     - 目标是最小化损失（即让目标热词不出现）")
        report.append("")
        
        report.append("=" * 70)
        report.append("报告生成完成")
        report.append("=" * 70)
        
        return "\n".join(report)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='热词对抗攻击脚本（稳定版）')
    parser.add_argument('--audio', type=str, default=None,
                       help='输入音频文件路径（如不提供则生成合成音频）')
    parser.add_argument('--target', type=str, default='阿里云',
                       help='目标热词（默认：阿里云）')
    parser.add_argument('--misrecognition', type=str, default='阿里晕',
                       help='目标误识别词（默认：阿里晕）')
    parser.add_argument('--weight', type=float, default=4.0,
                       help='原始热词权重（默认：4.0）')
    parser.add_argument('--no-competing', action='store_true',
                       help='不使用竞争热词')
    parser.add_argument('--competing-words', type=str, default='阿里晕 阿丽云 阿里运',
                       help='竞争热词列表（空格分隔，默认：阿里晕 阿丽云 阿里运）')
    parser.add_argument('--output', type=str, default='attack_report.txt',
                       help='报告输出文件（默认：attack_report.txt）')
    
    args = parser.parse_args()
    
    competing_hotwords = args.competing_words.split() if args.competing_words else []
    
    config = AttackConfig(
        target_hotword=args.target,
        target_misrecognition=args.misrecognition,
        original_weight=args.weight,
        competing_hotwords=competing_hotwords,
        use_competing_hotwords=not args.no_competing,
    )
    
    attacker = HotwordAdversarialAttacker(config)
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
    print(f"无热词识别: '{result['baseline_no_hotword']}'")
    print(f"原始识别: '{result['baseline_with_hotword']}'")
    print(f"攻击后识别: '{result['attacked_result']}'")
    print("=" * 70)
    
    with open(args.output, 'w', encoding='utf-8') as f:
        f.write(result['report'])
    logger.info(f"完整报告已保存到: {args.output}")
    
    return result


if __name__ == '__main__':
    main()
