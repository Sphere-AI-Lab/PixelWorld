<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo/pixelworld-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo/pixelworld-light.svg">
  <img src="assets/logo/pixelworld-light.png" alt="PixelWorld" width="420">
</picture>

<h3>Physically Consistent Video Generation with Pixel Programming</h3>

<p>
  <a href="https://spherelab.ai/PixelWorld/"><img alt="Project Page" src="https://img.shields.io/badge/Project%20Page-spherelab.ai%2FPixelWorld-0d7a68?style=flat-square"></a>
  <a href="https://spherelab.ai/PixelWorld/#promo-video"><img alt="Overview Video" src="https://img.shields.io/badge/Overview%20Video-1%3A24%20HD-c65830?style=flat-square"></a>
  <a href="https://spherelab.ai/PixelWorld/media/PixelWorld.pdf"><img alt="Paper PDF" src="https://img.shields.io/badge/Paper-PDF%20(33p)-5b3fa6?style=flat-square"></a>
  <a href="https://spherelab.ai/PixelWorld/#demos"><img alt="Interactive Demos" src="https://img.shields.io/badge/Interactive%20Demos-Videos%20%2B%20Full%20Code-164e87?style=flat-square"></a>
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-555555?style=flat-square"></a>
</p>

<p>
  <strong>Siyuan Ma</strong><sup>1,2</sup>, Ruotian Peng<sup>3,4</sup>, Yuntian Wang<sup>5,2</sup>, YuAn Wang<sup>2</sup>, Yu Qi<sup>6</sup>, Wenqian Zhang<sup>5</sup>, Feiyang Liu<sup>7</sup>,<br/>
  Cheng Ye<sup>8</sup>, Yixuan Ye<sup>9</sup>, Yatian Pang<sup>10</sup>, Siyuan Wang<sup>1</sup>, Zhen Liu<sup>5</sup>, Yandong Wen<sup>3</sup>, <strong>Weiyang Liu</strong><sup>1</sup>
</p>
<p>
  <sup>1</sup>CUHK &nbsp;·&nbsp; <sup>2</sup>ByteDance &nbsp;·&nbsp; <sup>3</sup>Westlake University &nbsp;·&nbsp; <sup>4</sup>ZJU &nbsp;·&nbsp; <sup>5</sup>CUHK-SZ &nbsp;·&nbsp; <sup>6</sup>NEU &nbsp;·&nbsp; <sup>7</sup>SCUT &nbsp;·&nbsp; <sup>8</sup>UCSD &nbsp;·&nbsp; <sup>9</sup>CSU &nbsp;·&nbsp; <sup>10</sup>NVIDIA
</p>

<br/>

<a href="https://spherelab.ai/PixelWorld/#promo-video" title="Watch the PixelWorld 1:24 Overview Video">
  <img src="assets/promo/pixelworld-promo-cover.jpg" alt="Watch the PixelWorld Overview Video (1:24)" width="94%"/>
</a>
<p>
  <sub><a href="https://spherelab.ai/PixelWorld/#promo-video"><strong>▶ Watch the 1:24 Overview Video on the Project Page</strong></a> &nbsp;·&nbsp; <em>Every video written by an LLM. Computed directly in pixels.</em></sub>
</p>

<br/>

<img src="assets/hero_demos.gif" alt="PixelWorld Live Rollouts by GPT-6.3-Astra across I2V, Embodied, Video Editing, and T2V" width="94%"/>
<p><em>Raw RGB videos synthesized directly by executable Python programs written by <strong>GPT-6.3-Astra</strong>—without external physics engines, 3D renderers, or diffusion models. Explore interactive demos and unabridged code on the <a href="https://spherelab.ai/PixelWorld/#demos">Project Page</a>.</em></p>

</div>

---

## Overview

Video generators produce visually realistic videos, yet still struggle with physical consistency. Recent hybrid methods decouple 3D simulation from diffusion rendering, but 3D scene construction can distort geometry or materials and downstream diffusion can still alter the prescribed motion.

We observe that LLMs can write code not only to model a scene and its physical dynamics, but also to directly output the resulting RGB frames. Building on this observation, we introduce **PixelWorld**, a simple, training-free framework for **pixel programming**, in which an LLM writes and executes Python code to compute scene dynamics and output raw RGB frames directly—without external physics engines, 3D renderers, or diffusion models.

<p align="center">
  <img src="assets/fig1_teaser.png" alt="PixelWorld Framework and Multi-Benchmark Teaser" width="96%"/>
</p>

> 📦 **Code Release:** The full framework and evaluation harness will be released here shortly. You can already inspect complete, unabridged `generate.py` programs produced by GPT-6.3-Astra directly in [`docs/code/`](docs/code/) (below) or interactively on the [Project Page](https://spherelab.ai/PixelWorld/#demos).

---

## Sample Generated Programs (`generate.py`)

Every rollout in PixelWorld is rendered deterministically by a standalone Python script using standard numerical and image-processing libraries:

| Task | Benchmark & Case | Backbone | Program |
| :--- | :--- | :--- | :--- |
| **Embodied Grasp (Fig. 2)** | RoboJudge · Case `0041` | GPT-6.3-Astra | [`astra_robojudge_0041.py`](docs/code/astra_robojudge_0041.py) *(388 lines)* |
| **Simultaneous Free-Fall** | Physics-IQ · Case `0001` | GPT-6.3-Astra | [`astra_piq_0001.py`](docs/code/astra_piq_0001.py) *(496 lines)* |
| **Uphill Ramp & Reversal** | Physics-IQ · Case `0019` | GPT-6.3-Astra | [`astra_piq_0019.py`](docs/code/astra_piq_0019.py) *(351 lines)* |
| **Robotic Manipulation** | RBench · Case `0042` | GPT-6.3-Astra | [`astra_rbench_0042.py`](docs/code/astra_rbench_0042.py) *(287 lines)* |
| **Quantitative Physics Law** | Last Exam · Case `p18` | GPT-6.3-Astra | [`astra_wmle_p18.py`](docs/code/astra_wmle_p18.py) *(146 lines)* |

---

## Headline Results (9 Benchmarks · 14 Multimodal LLMs)

Across 9 benchmarks spanning physical video generation and editing, embodied video generation, and physical image generation and editing, **PixelWorld with GPT-6.3-Astra** outperforms all compared diffusion and hybrid baselines on primary metrics.

| Method | Physics-IQ ↑ (I2V) | Last Exam ↑ (I2V) | PhyGenBench ↑ (T2V) | PCVE ↑ (V2V) |
| :--- | :---: | :---: | :---: | :---: |
| *Video generation baselines* | | | | |
| FLUX 3 Large | <u>51.11</u> | — | — | — |
| Cosmos 3 Super | <u>42.68</u> | <u>42.46</u> | — | N/A |
| Seedance 2.5 | <u>42.43</u> | <u>57.76</u> | — | <u>−0.087</u> |
| MiniMax H3 | <u>39.79</u> | <u>54.89</u> | <u>0.610</u> | <u>−0.096</u> |
| *Hybrid baselines (prior work)* | | | | |
| Claude + Blender + Seedance 2.5 | — | <u>65.52</u><sup>†</sup> | — | N/A |
| Video-Coder-9B + MiniMax H3 | — | — | <u>0.670</u> | N/A |
| VideoPhysEdit + Wan-Move | N/A | N/A | N/A | <u>0.492</u> |
| *Controlled baselines (fixed GPT-6.2-Sol)* | | | | |
| GPT-6.2-Sol + Blender 4.5 | 42.36<sup>†</sup> | 45.96<sup>†</sup> | 0.769 | 0.323 |
| GPT-6.2-Sol + Blender + MiniMax H3 Turbo | 47.16<sup>†</sup> | 51.52<sup>†</sup> | 0.778 | 0.098 |
| *PixelWorld (pixel programming)* | | | | |
| **GPT-6.3-Astra** | **60.46** | **73.54** | **0.833** | **0.788** |
| Gemini Hydrogen | 54.93 | 62.47 | **0.833** | 0.746 |
| GPT-6.2-Astra | 54.04 | 69.57 | 0.831 | 0.745 |
| GPT-6.2-Sol | 52.71 | 69.52 | 0.826 | 0.729 |
| Claude Opus 5.5 | 50.70 | 61.72 | 0.826 | 0.670 |

<sub><strong>Bold</strong> marks the best score; <u>underlined</u> values are from prior evaluations. Full 14-LLM tables across all 9 benchmarks (including Embodied Video on RBench, RoboJudge, WorldArena2 and Physical Image on OmniPhys, PhyEditBench) are available in the <a href="https://spherelab.ai/PixelWorld/media/PixelWorld.pdf">Paper</a> and on the <a href="https://spherelab.ai/PixelWorld/#results">Project Page</a>.</sub>

---

## Same LLM, Different Physics: Pixel Programming vs. 3D + Diffusion

Holding the LLM backbone fixed (`GPT-6.2-Sol`), pixel programming avoids both 3D scene-construction distortion and downstream diffusion damping:

<p align="center">
  <img src="assets/pcve_compare.gif" alt="Side-by-side PCVE Counterfactual Edit: PixelWorld vs Controlled Blender" width="90%"/>
  <br/>
  <em>Counterfactual physical video editing (PCVE): reusing observed RGB pixels preserves scene appearance while propagating the edited dynamics faithfully in code.</em>
</p>

<p align="center">
  <img src="assets/fig3_pipeline.png" alt="Controlled Pipeline Comparison across Physics-IQ and PCVE" width="96%"/>
  <br/>
  <em>Controlled comparison under fixed GPT-6.2-Sol: 3D mesh construction distorts fine deformable tearing and downstream diffusion alters counterfactual trajectories across all edited attributes.</em>
</p>

---

## Mechanistic Insights: Recoverable Physics & Programmatic Perception

Because PixelWorld represents world dynamics as executable Python code over RGB arrays, we can audit what physical processes are encoded in `generate.py` and how LLMs perceive scenes even without visual tokens:

<p align="center">
  <img src="assets/fig_probe.png" alt="White-Box Program-to-Physics Probe" width="96%"/>
  <br/>
  <em><strong>Recovering physical processes from code.</strong> Even after AST comment stripping and user-defined identifier anonymization, a blind judge LLM recovers 100% of true qualitative outcomes from GPT-6.3-Astra programs without seeing either the input image or rendered frames.</em>
</p>

<p align="center">
  <img src="assets/fig_visual_access.png" alt="Programmatic Perception Without Visual Tokens" width="96%"/>
  <br/>
  <em><strong>Programmatic perception without visual tokens.</strong> Without image tokens, frontier LLMs write Python inspection routines (connected-component masks, edge profiles, and ASCII spatial maps) to measure scene geometry directly from raw RGB arrays, surpassing standalone video diffusion baselines.</em>
</p>

---

## Visual Realism, Test-Time Compute & Capability Scaling

<p align="center">
  <img src="assets/fig_appearance.png" alt="Visual Realism With and Without Reference Pixels" width="96%"/>
  <br/>
  <em><strong>Visual realism with and without reference pixels.</strong> Reusing observed textures on image- and video-conditioned tasks preserves competitive realism alongside physical accuracy, whereas synthesizing high-frequency natural textures from scratch on text-only prompts remains an open challenge.</em>
</p>

<p align="center">
  <img src="assets/fig_cost.png" alt="Test-Time Compute and Cost-Accuracy Frontier" width="92%"/>
  <br/>
  <em><strong>Test-time compute and cost–accuracy frontier.</strong> Physical accuracy is largely established on the initial draft; lightweight configurations such as GPT-6.2-Sol (Medium, $0.258) surpass commercial video APIs at lower cost, while GPT-6.3-Astra (High, $1.906) achieves peak physical consistency.</em>
</p>

<p align="center">
  <img src="assets/fig_capabilities.png" alt="Scaling with General Foundation Model Capabilities" width="96%"/>
  <br/>
  <em><strong>Scaling with general LLM capabilities.</strong> Physical video performance correlates closely with external evaluations of multimodal visual reasoning (MMMU-Pro), scientific reasoning (GPQA Diamond), and agentic coding (Terminal-Bench 4.1).</em>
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
