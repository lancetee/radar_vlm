# 雷达 MiniMind-V 工程使用说明（中文）

本文面向当前 `/DATA/radar_vlm` 工程。本文只描述实际已经落地的功能，不包含尚未实现的自动参数估计或数值参数猜测。

## 1. 项目总体流程

本项目采用三条相互独立的链路：

1. **VLM 图文训练与推理**：CLIP ViT-B/16 提取时频图特征 → Vision Projector → MiniMind 文本模型。
2. **RAG 雷达知识检索**：公开雷达资料切 chunk、向量化、按调制类型检索。
3. **k-NN 开集识别**：CLIP ViT-B/16 的 pooled 特征与已知类别特征库比较，超过阈值判为 `UNKNOWN`。

三条链路共享视觉编码器，但不修改 `model/model_vlm.py` 中的视觉 token 替换逻辑。

## 2. 雷达类别统一名词表

以下名称是本工程的正式标签。数据集、训练文本、RAG、特征库和输出都应统一使用这些缩写。

| 缩写 | 全称 | 含义 |
|---|---|---|
| NS | Normal Signal | 单点频、载频型普通信号，无脉内调制 |
| LFM | Linear Frequency Modulation | 线性调频，即线性 chirp |
| BPSK | Binary Phase Shift Keying | 二进制相移键控 |
| FA | Frequency Agile | 频率敏捷/频率捷变 |
| FSK | Frequency Shift Keying | 频移键控 |
| FS | Frequency Stepping | 频率阶梯/频率步进 |
| MFW | Step Chirp（项目原训练标签） | 实际上是 Step Chirp/阶梯啁啾，不应理解为普通宽带频率调制 |
| GWN | Gaussian White Noise | 高斯白噪声 |

兼容说明：

- 高斯白噪声的正式类别缩写是 `GWN`（Gaussian White Noise）。
- 文件名可见的 `FFC`、`FSW`、`noise` 等历史标注只用于数据自动转换：
  - `FFC → FA`
  - `FSW → FS`
  - `noise/NOISE → NS`
  - `MFW → MFW`
  - `GWN → GWN`
- 不要把 MFW 自动解释为普通线性调频；它在本项目中明确代表 Step Chirp。

## 3. 当前主要目录

```text
model/                 CLIP 与 MiniMind 配置、Tokenizer、模型目录
out/                   纯语言权重和已训练 VLM 权重
datasets/              主要 JSONL 数据、预训练图、SFT 雷达图和评测图
trainer/               预训练与 SFT 训练入口
rag/                   RAG corpus、索引、检索脚本及��料来源
open_set/              特征库、k-NN 门控、UNKNOWN 描述和伪开集评测
scripts/web_demo_vlm.py 原生 MiniMind-V WebUI
inference_rag.py       RAG + k-NN 外层推理入口
instruction.md         本说明
```

现有主要权重：

```text
out/lm_512.pth
out/lm_768.pth
out/pretrain_vlm_512.pth
out/pretrain_vlm_768.pth
out/sft_vlm_512.pth
out/sft_vlm_768.pth
serverout/sft_vlm_512_0730.pth
serverout/sft_vlm_768_0801.pth
serverout/sft_vlm_768.pth
```

`serverout/` 中带日期的权重不是训练脚本默认读取目录；若使用它们，推理时需显式指定或复制到预期位置。

## 4. 环境准备

在项目根目录执行：

```bash
cd /DATA/radar_vlm
pip install -r requirements.txt
```

确认 CLIP ViT-B/16 权重存在：

```text
model/vision_model/clip-vit-base-patch16/
```

确认本地 BGE 权重存在：

```text
models/bge-small-zh-v1.5/
```

## 5. 按你的方式完成预训练

你的实际数据位于：

```text
datasets/pretrain_data.jsonl
datasets/pretrain_images/
```

训练脚本默认已经校正为上述路径。建议先确认纯语言基座权重存在：

```text
out/lm_512.pth
```

从项目根目录进入训练目录：

```bash
cd /DATA/radar_vlm/trainer
python train_pretrain_vlm.py \
  --epochs 4 \
  --hidden_size 512 \
  --num_hidden_layers 8 \
  --batch_size 32 \
  --learning_rate 1e-4 \
  --data_path ../datasets/pretrain_data.jsonl \
  --images_path ../datasets/pretrain_images \
  --save_dir ../out
```

预训练阶段只解冻 `vision_proj`，冻结视觉编码器和纯语言模型中间层。训练结束或保存点会生成：

```text
out/pretrain_vlm_512.pth
```

### 预训练 JSONL 格式

```json
{"image":"example.jpg","conversations":[{"role":"user","content":"<image>\n描述这张图"},{"role":"assistant","content":"对应图文描述"}]}
```

多图样本可用逗号分隔：

```json
{"image":"a.jpg,b.jpg","conversations":[]}
```

预训练脚本通过 196 个 `@` 图像占位符把一张 224×224 图像的 196 个 CLIP patch 投入 MiniMind；不要手动修改占位符替换逻辑。

## 6. 雷达 SFT 微调

你的雷达 SFT 数据位于：

```text
datasets/sft_TFI_data.jsonl
datasets/sft_TFI_images/
```

进入项目根目录后执行：

```bash
cd /DATA/radar_vlm/trainer
python train_sft_vlm.py \
  --epochs 4 \
  --hidden_size 512 \
  --num_hidden_layers 8 \
  --batch_size 32 \
  --learning_rate 1e-6 \
  --data_path ../datasets/sft_TFI_data.jsonl \
  --images_path ../datasets/sft_TFI_images \
  --save_dir ../out
```

脚本加载：

```text
out/pretrain_vlm_512.pth
```

并保存：

```text
out/sft_vlm_512.pth
```

如果只想补充分类式 UNKNOWN 样本并冻结 MiniMind 中间层，可使用：

```bash
python train_sft_vlm.py \
  --epochs 2 \
  --hidden_size 512 \
  --learning_rate 1e-6 \
  --freeze_llm 1 \
  --data_path ../dataset/sft_openset.jsonl \
  --images_path ../datasets/eval_images1
```

`--freeze_llm 1` 冻结 MiniMind transformer 和 `lm_head`，只保留视觉投影等未冻结参数可训练。它不会修改 `model_vlm.py` 的视觉 token 替换逻辑。

### 雷达 SFT assistant 输出

已训练子类继续使用正常类别名，如：

```text
LFM / BPSK / FA / FSK / FS / MFW / NS / GWN
```

UNKNOWN 样本固定为：

```json
{"type":"UNKNOWN","desc":"疑似未训练的调制子类，形态接近已知调制族。","nearest":"LFM-like"}
```

当前 `dataset/sft_openset.jsonl` 中没有参数区间字段。阶段三只做调制族和类别级描述，不猜中心频率、带宽、脉宽、斜率等数值。

## 7. 多卡训练

在 `trainer/` 中运行：

```bash
cd /DATA/radar_vlm/trainer
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 train_pretrain_vlm.py --epochs 4
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 train_sft_vlm.py --epochs 4 \
  --data_path ../datasets/sft_TFI_data.jsonl \
  --images_path ../datasets/sft_TFI_images
```

## 8. 原生 MiniMind-V 推理

从项目根目录执行：

```bash
cd /DATA/radar_vlm
python eval_vlm.py --load 0 --model_mode 1 --hidden_size 512 --out_dir out
```

原生权重模式读取：

```text
out/sft_vlm_512.pth
```

Transformers 权重模式：

```bash
python eval_vlm.py --load 1 --hidden_size 512
```

实际使用本项目目录下的权重时，建议优先使用 `--load 0`，并确保 `out_dir` 指向权重目录。

## 9. 当前 Web Demo

仓库中的原始 WebUI 位于：

```text
scripts/web_demo_vlm.py
```

从项目根目录运行更稳妥：

```bash
cd /DATA/radar_vlm/scripts
python web_demo_vlm.py --load 0
```

原生权重时它加载：

```text
../out/sft_vlm_512.pth
```

`scripts/web_demo_vlm.py` 已集成原始 MiniMind-V 对话、RAG 和 k-NN open-set：

- 已集成 k-NN 特征库门控，可自动判定 KNOWN/UNKNOWN。
- 已集成 RAG，可检索公开雷达资料。
- 未知类别会输出固定类别级 JSON，不猜参数数值。

可使用 `--disable-rag` 禁用增强并恢复纯原始图文对话模式。

### 已知类别的 RAG 回答流程

检测到已知调制类别后，Web Demo 会依次执行：

1. k-NN 判定为 `KNOWN`，并得到类别 `cls`。
2. 调用 `retrieve(cls, top_k=3)` 检索公开雷达资料。
3. 已知类别的识别、余弦距离、阈值和检索段落会打印到启动终端，便于调试；不会直接作为聊天气泡输出。每段检索文本最长保留约260字符，避免增强prompt过长和关键检索内容被裁剪。
4. 将识别句、检索段落和用户原问题拼成增强 prompt。
5. 再一次性调用 MiniMind 文本生成并完整解码；要求它先重申识别结果，再解释基本原理、时频特征和典型用途，不只复述识别句。一次性解码可避免流式输出在聊天界面中出现乱码或字符拼接问题；代码还会清理替换字符、控制字符和内部RAG标记，并在解码异常时提供结构化类别与RAG摘要回退。

频率步进（`FS`）的识别句固定为“该信号属于脉间频率步进信号（FS）”。RAG 没有检索到足够资料时，界面会明确提示不能编造用途；不会把普通 `FSK`、LFM 或 Costas 资料直接当作确认资料。

## 10. 构建 RAG 雷达知识库

当前公开来源记录在：

```text
rag/SOURCES.md
```

构建语料：

```bash
cd /DATA/radar_vlm
python rag/build_corpus.py
```

构建本地 BGE 索引：

```bash
python rag/build_index.py \
  --model /DATA/radar_vlm/models/bge-small-zh-v1.5
```

产物：

```text
rag/data/chunks.jsonl
rag/chunks.pkl
rag/index.faiss.npy
rag/index.faiss
```

当前环境没有 `faiss-cpu` 时会自动使用 NumPy 回退；安装成功后会优先使用 FAISS。

按类别检索：

```bash
python rag/retrieve.py LFM --top-k 3
python rag/retrieve.py BPSK --top-k 3
python rag/retrieve.py FA --top-k 3
python rag/retrieve.py FSK --top-k 3
python rag/retrieve.py FS --top-k 3
python rag/retrieve.py MFW --top-k 3
python rag/retrieve.py NS --top-k 3
python rag/retrieve.py GWN --top-k 3
```

按未知调制描述检索：

```bash
python -c "from rag.retrieve import retrieve_text; print(retrieve_text('疑似未训练的LFM调制子类', top_k=3))"
```

RAG 中的特殊缩写规则：

- MFW 检索时使用“step chirp/stepped chirp”，不能替换成普通 chirp 泛称。
- GWN 检索时使用“Gaussian white noise”，不要误写成其他缩写。
- NS 检索时使用“single-frequency signal/no modulation”，不能替换成窄带噪声或普通噪声。
- FA 是 Frequency Agile，不是普通 frequency shift；FS 是 Frequency Stepping，不是 FSK 的别名。

## 11. 构建 k-NN 开集特征库

特征提取点严格为：

```python
outputs = vision_model.vision_model(pixel_values=pixel_values)
hidden = outputs.last_hidden_state  # (B, 197, 768)
patches = hidden[:, 1:, :]          # (B, 196, 768)
pooled = patches.mean(dim=1)         # (B, 768)
```

其中：

- 224×224 图像被 CLIP ViT-B/16 切成 14×14=196 个 patch。
- 每个 patch 特征维度是 768。
- patch 均值池化得到 768-D 向量。
- 不使用 CLS 替代 pooled patch；如需 CLS 可显式传 `--pool cls`。
- pooled 在 `VisionProj(768→LLM hidden size)` 之前完成。

构建特征库：

```bash
cd /DATA/radar_vlm
python open_set/feature_bank.py \
  --input datasets/eval_images \
  --train-types 'NS,LFM,BPSK,FA,FSK,FS,MFW,GWN'
```

产物：

```text
open_set/bank.npz
open_set/train_types.json
```

每个新图向量与特征库执行余弦距离；距离超过自动阈值 `τ` 判为 `UNKNOWN`。

测试已知雷达图：

```bash
python open_set/knn_gate.py \
  --image datasets/eval_images/LFM_SNR_-6_192.jpg \
  --k 1
```

测试未知非雷达图：

```bash
python open_set/knn_gate.py \
  --image datasets/eval_images1/太空宇航员-Astronaut-Space.jpg \
  --k 1
```

伪开集评测：

```bash
python open_set/eval_openset.py --bank open_set/bank.npz --k 1
```

留一个已知类作为伪未知类，脚本输出：

- `AUROC`
- known accuracy proxy
- known recall
- unknown recall
- balanced accuracy
- 自动阈值 `τ`

## 12. UNKNOWN 描述与语义 RAG

UNKNOWN 类别级描述：

```bash
python open_set/describe_unknown.py --nearest FA
```

输出不会包含参数区间：

```json
{"type":"UNKNOWN","desc":"疑似未训练的调制子类","nearest":"frequency-hopping-like"}
```

描述文本再送入 `retrieve_text()` 做语义检索，不只按类别缩写查询。

## 13. 端到端 RAG + k-NN Demo

已知雷达图：

```bash
python inference_rag.py \
  --image datasets/eval_images/LFM_SNR_-6_192.jpg \
  --top-k 3
```

未知图：

```bash
python inference_rag.py \
  --image datasets/eval_images1/太空宇航员-Astronaut-Space.jpg \
  --top-k 3
```

已知图输出：

```text
KNOWN + 最近类别 + k-NN距离 + 类别 RAG段落
```

未知图输出：

```text
UNKNOWN + nearest类别族 + 类别级描述 + 描述语义 RAG段落
```

当前 Demo 使用 CLIP 特征、k-NN 和 RAG；不加载 MiniMind LLM 文本分支生成完整自然语言介绍。因此它不是直接替代原始 WebUI，而是可单独运行的开集与检索验证入口。

## 14. 原始训练是否符合你的思路

**是，核心流程符合。**

你所述流程对应：

```text
out/lm_*.pth
  → datasets/pretrain_data.jsonl + datasets/pretrain_images
  → out/pretrain_vlm_*.pth
  → datasets/sft_TFI_data.jsonl + datasets/sft_TFI_images
  → out/sft_vlm_*.pth
  → scripts/web_demo_vlm.py / eval_vlm.py
```

实现细节与原始思路完全一致的是：

- 使用 CLIP ViT-B/16，不是 SigLIP2。
- Projector 前冻结视觉编码器。
- Pretrain 冻结除 `vision_proj` 外的所有参数。
- SFT 加载预训练权重并微调图文对话。
- 原始 WebUI 使用相同视觉占位符机制。
- 新增 RAG/open-set 没有修改视觉 token 替换逻辑。

需要注意的实际偏差：

1. 训练脚本位于 `trainer/`，不要在项目根目录直接照搬旧 README 中的相对路径运���。
2. 用户真实数据位于 `datasets/`，不是脚本原来默认的 `dataset/`。
3. 雷达 TFI SFT 应使用 `datasets/sft_TFI_data.jsonl + datasets/sft_TFI_images`，不是通用 `sft_data.jsonl + sft_images`。
4. 原始 Web Demo 已集成 RAG/open-set；可使用 `--disable-rag` 禁用增强并回退到纯原始对话。
5. k-NN 银行不会复制 MiniMind 决策；它只负责视觉开集门控。
6. 当前 UNKNOWN 描述是类别级回退，不会输出参数区间。
7. 当前公开语料下载受网络影响时，会记录公开来源摘要；最终重跑应使用完整公开网页或 PDF。

## 15. 直接可用性结论

### 可以直接使用

- Pretrain/SFT 训练入口。
- 原生权重推理和 Web Demo。
- RAG corpus 建库和检索。
- CLIP pooled 特征库构建。
- k-NN UNKNOWN 门控。
- 留一伪开集评测。
- UNKNOWN 类别级描述和描述文本 RAG。
- `inference_rag.py` 已知/未知端到端示例。

### 原始 WebUI 的增强接线已完成

- k-NN gate 已接入 `scripts/web_demo_vlm.py` 的图像上传和对话流程。
- 已知类别会把检索段落拼成新 prompt，再调用 `model.generate()`。
- 未知类别会调用 `describe_unknown()` 和 `retrieve_text()`，并固定返回类别级 JSON。

增强接线不重训视觉侧，也不改 `model_vlm.py`。

## 16. 启动集成后的 Web Demo

```bash
cd /DATA/radar_vlm/scripts
python web_demo_vlm.py --load 0
```

无需额外传入特征库、RAG、top-k 或端口参数；脚本默认启用增强，特征库和检索参数使用现有默认值。

纯原始对话模式：

```bash
python web_demo_vlm.py --load 0 --disable-rag
```

## 17. 推荐最终操作顺序

```bash
cd /DATA/radar_vlm

# 1. 重新构建公开雷达知识库
python rag/build_corpus.py
python rag/build_index.py --model /DATA/radar_vlm/models/bge-small-zh-v1.5

# 2. 构建 k-NN 已知类特征库
python open_set/feature_bank.py \
  --input datasets/eval_images \
  --train-types 'NS,LFM,BPSK,FA,FSK,FS,MFW,GWN'

# 3. 检查已知图、未知图
python inference_rag.py --image datasets/eval_images/LFM_SNR_-6_192.jpg --top-k 3
python inference_rag.py --image datasets/eval_images1/太空宇航员-Astronaut-Space.jpg --top-k 3

# 4. 如果需要重新训练雷达 SFT
cd trainer
python train_sft_vlm.py \
  --epochs 4 \
  --hidden_size 512 \
  --data_path ../datasets/sft_TFI_data.jsonl \
  --images_path ../datasets/sft_TFI_images \
  --save_dir ../out

# 5. 启动原始界面
cd /DATA/radar_vlm/scripts
python web_demo_vlm.py --load 0
```

