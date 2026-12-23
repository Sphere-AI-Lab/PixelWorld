<div align="center">
  <h1>PixelWorld</h1>
  <p><strong>Physically Consistent Video Generation with Pixel Programming</strong></p>
  <p>
    <a href="https://spherelab.ai/PixelWorld/"><img alt="Project Page" src="https://img.shields.io/badge/Project-spherelab.ai%2FPixelWorld-1e6f50.svg"></a>
    <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
  </p>
</div>

---

## Overview

**PixelWorld** is a simple, training-free framework and evaluation suite for *pixel programming*, in which a multimodal LLM writes and executes Python code to compute both scene dynamics and raw RGB frames directly—without an external physics engine, 3D renderer, or diffusion model.

- 🌐 **Project Page (Interactive Demos & Complete Generated Programs):** [https://spherelab.ai/PixelWorld/](https://spherelab.ai/PixelWorld/)
- 📦 **Code Release:** Coming soon.

## Highlights

- **Unified Pixel Programming Paradigm:** One training-free coding-agent interface unifies image-to-video, text-to-video, video editing, embodied video generation, and physical image generation and editing directly in RGB pixel space.
- **9 / 9 Benchmarks:** Evaluated across 14 multimodal LLMs and 9 physical benchmarks (`Physics-IQ`, `World Models' Last Exam`, `PhyGenBench`, `PCVE`, `RBench`, `RoboJudge`, `WorldArena2`, `OmniPhys`, `PhyEditBench`), where PixelWorld with GPT-6.3-Astra matches or outperforms all compared diffusion and hybrid baselines.
- **Controlled Pipeline Comparison:** Holding GPT-6.2-Sol fixed, pixel programming outperforms both Blender programming and Blender followed by MiniMax H3 Turbo across all four video benchmarks.

## Citation

```bibtex
@article{ma2026pixelworld,
  title   = {PixelWorld: Physically Consistent Video Generation with Pixel Programming},
  author  = {Ma, Siyuan and Peng, Ruotian and Wang, Yuntian and Wang, YuAn and Qi, Yu and Zhang, Wenqian and Liu, Feiyang and Ye, Cheng and Ye, Yixuan and Pang, Yatian and Wang, Siyuan and Liu, Zhen and Wen, Yandong and Liu, Weiyang},
  journal = {arXiv preprint},
  year    = {2026}
}
```
