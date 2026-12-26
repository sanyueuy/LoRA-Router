# LoRA-Router

[中文说明](#中文说明) · [Research article](https://aimai.me/en/posts/2026-11-23-when-lora-breaks-composition/) · [MIT](LICENSE)

Choose how to sample **before committing to a full render**. This package takes a measurement from LoRA-XRay and returns an explicit strategy. All thresholds in the examples are illustrative.

```mermaid
flowchart LR
  X[LoRA-XRay low] --> R[LoRA Router]
  R -->|Small change| F[Full adapter]
  R -->|Middle range| A[Early attention lock]
  R -->|Large change| B[Base]
  F --> S[LoRA Anchor sampler]
  A --> S
  B --> S
```

## ComfyUI example

[Download the 22-node workflow](https://github.com/sanyueuy/LoRA-Router/releases/download/v0.1.0/LoRA-suite.json) · [Workflow source](examples/suite.json) · [API graph](examples/suite-api.json)

From your ComfyUI directory install the extensions you need. The example uses all five. Skip clones you already installed and restart ComfyUI.

```sh
git clone https://github.com/sanyueuy/LoRA-XRay.git custom_nodes/LoRA-XRay
git clone https://github.com/sanyueuy/LoRA-Inspector.git custom_nodes/LoRA-Inspector
git clone https://github.com/sanyueuy/LoRA-Router.git custom_nodes/LoRA-Router
git clone https://github.com/sanyueuy/LoRA-Anchor.git custom_nodes/LoRA-Anchor
git clone https://github.com/sanyueuy/Image-Eval.git custom_nodes/Image-Eval
```

Drop `examples/suite.json` on the canvas. Select FLUX.1-dev, CLIP-L, T5-XXL, the FLUX VAE and a supported linear LoRA. Pick the same LoRA in the loader and Inspector. All filenames are placeholders. The example **runs a probe and two full sampling passes**. It previews the base, selected result and a difference image. Keep seeds, prompts, sizes and schedules matched. Choose a GPU and resolution that fit your memory budget.

To use the router alone, connect both MODEL branches and the probe's `low` output. Connect `policy` to LoRA Anchor along with the original base and LoRA branches. Use `reason` for a text preview. The `model` socket selects the base only for the base policy. A standard KSampler connected to that socket cannot apply the two interventions. The Boolean `needs_anchor_sampler` flags those cases.

## Standalone CLI

Python 3.10+ with the standard library suffices.

```sh
python lora_router.py route probe.example.json --anchor-at 0.15 --revert-at 0.4
python lora_router.py fit calibration.example.json
python -m unittest discover -s tests -v
```

By default the CLI reads `scores.low` from an XRay report. Below `anchor_at` it returns `full`, from that boundary up to `revert_at` it returns `anchor`, and at or above the latter it returns `base`. The default thresholds are examples. Pick cutoffs on paired images from your own setup, then assess separate held-out data.

## Optional research rule

The study used additional cross-prompt and intervention measurements **not produced by the basic XRay node**. Supply them explicitly using `route report.json --research research.example.json`, or paste the [example object](research.example.json) into `research_json`. The connected low score is used in both cases.

- `identity` is the positive part of wide minus portrait Q/K-vs-V retention, multiplied by the early single-stream shift on the portrait.
- `qkv` is the measured Q/K-vs-V retention and `context` the context narrowing ratio. Use consistent definitions on training and evaluation data.
- `fit` reads [synthetic development rows](calibration.example.json). Supply binary labels `drift` and `repairable` from independent evaluations. It uses Youden's J on midpoint cutoffs, a median plus three scaled MADs for identity, and the high-drift non-outlier subset for the last two cutoffs when sufficient. Otherwise it uses the development set.
- Below the fitted low threshold the adapter passes through. High identity coupling falls back to the base. A low Q/K or context measurement selects `surface`. Otherwise the strategy is `anchor`.

These toy rows demonstrate the interface. There is no pretrained classifier or claim that routing improves every composition. ComfyUI 0.50.0 validated the example connections. Small random CPU models exercised the probe, router and sampler. Full-size generation is unverified.

## 中文说明

这是整组工具的接线入口。安装上面五个节点仓库，重启 ComfyUI，把 [suite.json](examples/suite.json) 拖到画布。请替换本机模型、文本编码器、VAE 和 LoRA 文件名。加载器与 Inspector 选择同一个 LoRA。示例会执行一次探针和两次完整采样，分别预览基座图、路由结果和差异图。

普通模式只需要 XRay 的 `low` 分数。低于第一个阈值直接使用 LoRA，中间段选择早期注意力锁定，达到第二个阈值时退回基座。把 `policy` 接给 Anchor 才能执行干预。单独把 `model` 接给普通采样器只能选模型。

0.15 和 0.4 是演示参数。研究模式还需要人像和宽景的独立对照测量，不能从普通 XRay 分数推断。校准文件是合成例子，不能当作研究结论。

[研究原文](https://aimai.me/posts/2026-11-23-when-lora-breaks-composition/) · [LoRA-Inspector](https://github.com/sanyueuy/LoRA-Inspector) · [LoRA-XRay](https://github.com/sanyueuy/LoRA-XRay) · [LoRA-Anchor](https://github.com/sanyueuy/LoRA-Anchor) · [Image-Eval](https://github.com/sanyueuy/Image-Eval) · [Blind-AB](https://github.com/sanyueuy/Blind-AB)
