<div align="center">

<h1>PixelWorld</h1>
<h3>Physically Consistent Video Generation with Pixel Programming</h3>

<p>
  <a href="https://spherelab.ai/PixelWorld/"><img alt="Project Page" src="https://img.shields.io/badge/Project%20Page-spherelab.ai%2FPixelWorld-1e6f50?style=flat-square"></a>
  <a href="https://spherelab.ai/PixelWorld/#demos"><img alt="Interactive Demos" src="https://img.shields.io/badge/Interactive%20Demos-Videos%20%2B%20Full%20Code-164e87?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-555555?style=flat-square"></a>
</p>

<p>
  <strong>Siyuan Ma</strong><sup>1,2</sup>, Ruotian Peng<sup>3,4</sup>, Yuntian Wang<sup>5,2</sup>, YuAn Wang<sup>2</sup>, Yu Qi<sup>6</sup>, Wenqian Zhang<sup>5</sup>, Feiyang Liu<sup>7</sup>, Cheng Ye<sup>8</sup>, Yixuan Ye<sup>9</sup>, Yatian Pang<sup>10</sup>, Siyuan Wang<sup>1</sup>, Zhen Liu<sup>5</sup>, Yandong Wen<sup>3</sup>, <strong>Weiyang Liu</strong><sup>1</sup>
</p>
<p>
  <sup>1</sup>CUHK &nbsp;·&nbsp; <sup>2</sup>ByteDance &nbsp;·&nbsp; <sup>3</sup>Westlake University &nbsp;·&nbsp; <sup>4</sup>ZJU &nbsp;·&nbsp; <sup>5</sup>CUHK-SZ &nbsp;·&nbsp; <sup>6</sup>NEU &nbsp;·&nbsp; <sup>7</sup>SCUT &nbsp;·&nbsp; <sup>8</sup>UCSD &nbsp;·&nbsp; <sup>9</sup>CSU &nbsp;·&nbsp; <sup>10</sup>NVIDIA
</p>

<br/>

<img src="assets/hero_demos.gif" alt="PixelWorld Live Rollouts by GPT-6.3-Astra across I2V, Embodied, Video Editing, and T2V" width="96%"/>
<p><em>Four raw RGB videos generated directly by executable Python programs written by <strong>GPT-6.3-Astra</strong>—no physics engine, 3D renderer, or diffusion model. Explore interactive demos and unabridged code on the <a href="https://spherelab.ai/PixelWorld/#demos">Project Page</a>.</em></p>

</div>

---

## Overview

Modern video generators produce visually realistic videos, yet still struggle with physical consistency. Hybrid methods decouple 3D simulation from diffusion rendering, but 3D scene construction can distort geometry or materials and downstream diffusion can still alter the prescribed motion or background.

We introduce **pixel programming** and **PixelWorld**, a simple, training-free framework and evaluation suite in which a multimodal LLM writes and executes Python code to compute both scene dynamics and raw RGB frames directly—without an external physics engine, 3D renderer, or diffusion model.

<p align="center">
  <img src="assets/fig1_teaser.png" alt="PixelWorld Framework and Multi-Benchmark Teaser" width="96%"/>
</p>

> 📦 **Code Release:** The full framework and evaluation suite will be released here soon. In the meantime, you can inspect complete, unabridged `generate.py` programs produced by GPT-6.3-Astra right in this repository (below) or interactively on the [Project Page](https://spherelab.ai/PixelWorld/).

---

## Sample Generated Programs (`generate.py`)

Every video in PixelWorld is rendered deterministically by a single standalone Python script using only standard numerical and image-processing libraries:

| Task | Benchmark & Case | Backbone | Program |
| :--- | :--- | :--- | :--- |
| **Embodied Grasp (Fig. 2)** | RoboJudge · Case `0041` | GPT-6.3-Astra | [`astra_robojudge_0041.py`](docs/code/astra_robojudge_0041.py) *(388 lines)* |
| **Simultaneous Free-Fall** | Physics-IQ · Case `0001` | GPT-6.3-Astra | [`astra_piq_0001.py`](docs/code/astra_piq_0001.py) *(496 lines)* |
| **Uphill Ramp & Reversal** | Physics-IQ · Case `0019` | GPT-6.3-Astra | [`astra_piq_0019.py`](docs/code/astra_piq_0019.py) *(351 lines)* |
| **Robotic Manipulation** | RBench · Case `0042` | GPT-6.3-Astra | [`astra_rbench_0042.py`](docs/code/astra_rbench_0042.py) *(287 lines)* |
| **Quantitative Physics Law** | Last Exam · Case `p18` | GPT-6.3-Astra | [`astra_wmle_p18.py`](docs/code/astra_wmle_p18.py) *(146 lines)* |

---

## Headline Results (9 Benchmarks · 14 Multimodal LLMs)

Across 9 benchmarks spanning physical video generation/editing, embodied video generation, and physical image generation/editing, **PixelWorld with GPT-6.3-Astra** matches or outperforms all compared video diffusion, image diffusion, and hybrid baselines.

| Method | Physics-IQ ↑ (I2V) | Last Exam ↑ (I2V) | PhyGenBench ↑ (T2V) | PCVE ↑ (V2V) |
| :--- | :---: | :---: | :---: | :---: |
| *Video generation baselines* | | | | |
| FLUX 3 Large | <u>51.11</u> | — | — | — |
| Seedance 2.5 | <u>42.43</u> | <u>57.76</u> | — | <u>−0.087</u> |
| MiniMax H3 | <u>39.79</u> | <u>54.89</u> | <u>0.610</u> | <u>−0.096</u> |
| *Hybrid baselines (prior work)* | | | | |
| Claude + Blender + Seedance 2.5 | — | <u>65.52</u> | — | N/A |
| Video-Coder-9B + MiniMax H3 | — | — | <u>0.670</u> | N/A |
| VideoPhysEdit + Wan-Move | N/A | N/A | N/A | <u>0.492</u> |
| *Controlled baselines (fixed GPT-6.2-Sol)* | | | | |
| GPT-6.2-Sol + Blender 4.5 | 42.36 | 45.96 | 0.769 | 0.323 |
| GPT-6.2-Sol + Blender + MiniMax H3 Turbo | 47.16 | 51.52 | 0.778 | 0.098 |
| *PixelWorld (pixel programming)* | | | | |
| **GPT-6.3-Astra** | **60.46** | **73.54** | **0.833** | **0.788** |
| Gemini Hydrogen | 54.93 | 62.47 | **0.833** | 0.746 |
| GPT-6.2-Astra | 54.04 | 69.57 | 0.831 | 0.745 |
| GPT-6.2-Sol | 52.71 | 69.52 | 0.826 | 0.729 |
| Claude Opus 5.5 | 50.70 | 61.72 | 0.826 | 0.670 |

<sub><strong>Bold</strong> marks the best score. <u>Underlined</u> values are reported from prior work or official leaderboards. Full 14-LLM tables across all 9 benchmarks are available on the <a href="https://spherelab.ai/PixelWorld/#results">Project Page</a>.</sub>

---

## Same LLM, Different Physics: Pixel Programming vs. 3D + Diffusion

Holding the LLM backbone fixed, pixel programming avoids both 3D scene construction distortion and downstream diffusion drift:

<p align="center">
  <img src="assets/pcve_compare.gif" alt="Side-by-side PCVE Counterfactual Edit: PixelWorld vs Controlled Blender" width="90%"/>
  <br/>
  <em>Counterfactual physical video edit (PCVE): reusing observed RGB pixels preserves exact scene appearance while propagating the edited dynamics faithfully in code.</em>
</p>

<p align="center">
  <img src="assets/fig3_pipeline.png" alt="Controlled Pipeline Failure Modes on Physics-IQ" width="96%"/>
  <br/>
  <em>Controlled comparison under fixed GPT-6.2-Sol on Physics-IQ: Blender freezes unstable stacks or distorts deformable tearing, and MiniMax H3 inherits or smears the error.</em>
</p>

---

## Mechanistic Insights: White-Box Physics Probing & Programmatic Perception

Because PixelWorld outputs executable Python programs rather than opaque latent activations, we can directly probe what physical knowledge is encoded inside `generate.py` and how LLMs perceive scenes without a visual encoder:

<p align="center">
  <img src="assets/fig_probe.png" alt="White-Box Program-to-Physics Probe and Code Error Evolution" width="96%"/>
  <br/>
  <em><strong>Program-to-Physics Probe.</strong> Even after AST comment stripping and identifier anonymization, a blind evaluator recovers 100% of true qualitative outcomes from GPT-6.3-Astra programs (vs. 8.3% prompt-only), while structural physics errors drop from 54.2% to 4.2% across LLM tiers.</em>
</p>

<p align="center">
  <img src="assets/fig_visual_access.png" alt="Programmatic Perception vs Visual Frame Inspection" width="96%"/>
  <br/>
  <em><strong>Programmatic perception without a visual encoder.</strong> Deprived of image viewing, LLMs construct a compensatory perception pipeline in Python (ASCII spatial grids, connected-component masks, gradient profiles, and multi-frame trackers), preserving 2D Spatial IoU nearly losslessly while visual inspection resolves holistic support drop-offs.</em>
</p>

---

## Visual Quality & Efficiency

<p align="center">
  <img src="assets/fig_appearance.png" alt="Visual Quality Comparison With and Without Reference Pixels" width="96%"/>
  <br/>
  <em><strong>Visual quality with and without reference pixels.</strong> With reference pixels (I2V &amp; video editing), observed-texture reuse approaches diffusion realism while preserving physical outcomes. Without reference pixels (T2V), physical plausibility and natural texture realism decouple cleanly.</em>
</p>

<p align="center">
  <img src="assets/fig_cost.png" alt="Empirical Physics-IQ Score vs Cost Frontier" width="68%"/>
  <br/>
  <em><strong>Empirical accuracy–cost frontier across all 29 priced configurations.</strong> Lightweight configurations such as GPT-6.1-Sol (Low, $0.043) and GPT-6.2-Sol (Medium, $0.258) outperform commercial video APIs at lower token cost, while GPT-6.3-Astra (High, $1.906) sets the accuracy ceiling at 60.46.</em>
</p>

---

## Citation

```bibtex
@article{ma2026pixelworld,
  title   = {PixelWorld: Physically Consistent Video Generation with Pixel Programming},
  author  = {Ma, Siyuan and Peng, Ruotian and Wang, Yuntian and Wang, YuAn and Qi, Yu and Zhang, Wenqian and Liu, Feiyang and Ye, Cheng and Ye, Yixuan and Pang, Yatian and Wang, Siyuan and Liu, Zhen and Wen, Yandong and Liu, Weiyang},
  journal = {arXiv preprint},
  year    = {2026}
}
```
