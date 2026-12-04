import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import torch
import warnings
import gradio as gr
from PIL import Image
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_vlm import MiniMindVLM, VLMConfig
from transformers import logging as hf_logging
from pathlib import Path

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from open_set.feature_bank import extract_clip_feature
from open_set.knn_gate import load_bank, fit_threshold, classify
from open_set.describe_unknown import describe_unknown
from rag.retrieve import retrieve, retrieve_text


hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')


open_set_X = None
open_set_y = None
open_set_tau = None

RADAR_CATEGORY_INFO = {
    'NS': ('Normal Signal', '单点频/载频信号，无脉内调制。时频图通常表现为较稳定的单一频率线。'),
    'LFM': ('Linear Frequency Modulation', '线性调频信号，频率随时间近似线性变化，脉内时频图呈斜线或chirp形态；常用于脉冲压缩与测距。'),
    'BPSK': ('Binary Phase Shift Keying', '二进制相移键控，利用两个相位状态表示比特；脉内相位发生180度切换。'),
    'FA': ('Frequency Agile', '频率敏捷信号，脉间载频在多个频点间改变或捷变，时频图呈离散跳频/频率敏捷模式。'),
    'FSK': ('Frequency Shift Keying', '频移键控，符号由离散载频或频率状态表示；雷达时频图中可表现为多个分离或阶梯式频率分量。'),
    'FS': ('Frequency Stepping', '脉间频率步进信号，载频按离散频率序列逐脉冲改变；可合成更宽有效带宽以提高距离分辨率。'),
    'MFW': ('Step Chirp', '阶梯啁啾信号，以阶梯或分段方式变化频率，不是普通连续线性chirp。'),
    'GWN': ('Gaussian White Noise', '高斯白噪声，频谱较宽且无稳定确定调制结构。'),
}


def sanitize_chat_response(text):
    """清理模型解码文本中的控制符、替换符和内部RAG标记。"""
    if not text:
        return ''
    text = str(text).replace('\ufffd', '')
    text = ''.join(ch for ch in text if ch in '\n\t' or ord(ch) >= 32)
    markers = (
        '[开集门控：', '[识别调制类别：', '[k-NN余弦距离：',
        '[雷达公开资料检索（RAG）]', '[回答要求]', '[RAG prompt preview]',
        '来源：http', '来源：https'
    )
    for marker in markers:
        text = text.replace(marker, '')
    text = '\n'.join(line.strip() for line in text.splitlines() if line.strip())
    return text.strip()


def init_model(lm_config):
    model_dir = os.path.join(ROOT, 'model')
    clip_dir = os.path.join(model_dir, 'vision_model', 'clip-vit-base-patch16')
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    if args.load == 0:
        moe_path = '_moe' if lm_config.use_moe else ''
        out_dir = args.out_dir
        if not os.path.isabs(out_dir):
            out_dir = os.path.join(ROOT, out_dir)
        ckp = os.path.join(out_dir, f'sft_vlm_{lm_config.hidden_size}{moe_path}.pth')
        model = MiniMindVLM(lm_config, vision_model_path=clip_dir)
        state_dict = torch.load(ckp, map_location=args.device)
        model.load_state_dict({k: v for k, v in state_dict.items() if 'mask' not in k}, strict=False)
    else:
        transformers_model_path = os.path.join(ROOT, 'MiniMind2-V')
        tokenizer = AutoTokenizer.from_pretrained(transformers_model_path)
        model = AutoModelForCausalLM.from_pretrained(transformers_model_path, trust_remote_code=True)
        model.vision_encoder, model.processor = MiniMindVLM.get_vision_model(clip_dir)

    print(f'VLM参数量：{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f} 百万')

    vision_model, preprocess = model.vision_encoder, model.processor
    return model.eval().to(args.device), tokenizer, vision_model.to(args.device), preprocess


def init_rag_open_set():
    global open_set_X, open_set_y, open_set_tau
    if not args.enable_rag:
        print('[RAG/open-set] 已通过 --disable-rag 禁用')
        open_set_X, open_set_y, open_set_tau = None, None, None
        return
    bank_path = args.bank if os.path.isabs(args.bank) else os.path.join(ROOT, args.bank)
    if not os.path.exists(bank_path):
        print(f'[RAG/open-set] 特征库不存在：{bank_path}，将禁用开集门控')
        open_set_X, open_set_y, open_set_tau = None, None, None
        return
    X, y = load_bank(bank_path)
    fit = fit_threshold(X, y, args.knn_k)
    open_set_X, open_set_y = X, y
    open_set_tau = args.tau if args.tau is not None else fit['tau']
    print(f'[RAG/open-set] 已加载特征库：{X.shape[0]} 条，768-D，τ={open_set_tau:.6f}')


class CustomStreamer(TextStreamer):
    def __init__(self, tokenizer, queue):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.queue = queue
        self.tokenizer = tokenizer

    def on_finalized_text(self, text: str, stream_end: bool = False):
        self.queue.put(text)
        if stream_end:
            self.queue.put(None)


def chat(prompt, current_image_path):
    global temperature, top_p

    image = Image.open(current_image_path).convert('RGB')
    pixel_values = MiniMindVLM.image2tensor(image, preprocess).to(args.device).unsqueeze(0)

    gate_prefix = ''
    cls_name = '未知调制'
    rag_passages = []
    if args.enable_rag and open_set_X is not None:
        query = extract_clip_feature(
            Path(current_image_path), preprocess, vision_model, args.device, pool='mean'
        )
        cls, distance, unknown, nearest = classify(
            open_set_X, open_set_y, query, open_set_tau, args.knn_k
        )
        cls_name = cls

        if unknown:
            result = describe_unknown(cls)
            if args.enable_rag:
                result['description_rag'] = retrieve_text(result['desc'], top_k=args.top_k)
            gate_prefix = (
                '[开集门控：UNKNOWN]\n'
                f'[最近已知调制族：{result["nearest"]}]\n'
                f'[k-NN余弦距离：{distance:.6f}，阈值：{open_set_tau:.6f}]\n'
                f'[类别级描述：{result["desc"]}]\n'
            )
            if result.get('description_rag'):
                passages = []
                for i, row in enumerate(result['description_rag'], 1):
                    passages.append(f"{i}. [{row['source_url']}] {row['text']}")
                gate_prefix += '[语义检索资料]\n' + '\n'.join(passages) + '\n'
            import json as _json
            yield _json.dumps(result, ensure_ascii=False, indent=2)
            return

        rag_passages = retrieve(cls, top_k=args.top_k) if args.enable_rag else []
        gate_prefix = (
            f'[开集门控：KNOWN]\n'
            f'[识别调制类别：{cls}]\n'
            f'[k-NN余弦距离：{distance:.6f}，阈值：{open_set_tau:.6f}]\n'
        )
        if rag_passages:
            gate_prefix += '[雷达公开资料检索（RAG）]\n'
            for i, row in enumerate(rag_passages, 1):
                snippet = str(row['text']).strip()
                if len(snippet) > 260:
                    snippet = snippet[:260].rstrip() + '…'
                gate_prefix += f"{i}. {snippet}\n   来源：{row['source_url']}\n"
        else:
            gate_prefix += '[雷达公开资料检索（RAG）]\n未检索到足够资料，本次回答不得编造用途，请明确说明。\n'
        gate_prefix += '[回答要求]\n'
        if cls == 'FS':
            gate_prefix += '识别句应为：该信号属于脉间频率步进信号（FS）\n'
        else:
            gate_prefix += f'识别句应为：该信号属于 {cls}\n'
        gate_prefix += (
            '请先输出上述识别句；接着逐条引用RAG资料解释基本原理、时频特征和典型用途；'
            '不要只复述识别句；如果资料没有明确用途，不要编造用途。\n'
        )

        full_name, category_note = RADAR_CATEGORY_INFO.get(cls, (cls, '该类别的公开资料待补充。'))
        response = f'识别类别：{cls}（{full_name}）\n'
        response += f'基本说明：{category_note}\n'
        if rag_passages:
            response += '公开资料检索（RAG）：\n'
            for i, row in enumerate(rag_passages, 1):
                response += f'{i}. {str(row["text"]).strip()}\n'
                response += f'   来源：{row["source_url"]}\n'
            response += '用途说明：以上资料只支持频移式时频特征和一般雷达应用背景；具体用途需结合实际雷达体制、工作频段和系统参数确定。'
        else:
            response += '公开资料检索（RAG）：未检索到足够资料，具体用途不作推断。'
        yield response
        return

    if gate_prefix:
        # gate_prefix 是增强模型输入，不作为聊天界面输出。
        # 使用终端打印便于调试 RAG 是否触发及检索了哪些段落。
        print('\n[RAG prompt preview]\n' + gate_prefix)
        prompt = gate_prefix + '\n用户原问题：' + prompt
    prompt = f'{lm_config.image_special_token}\n{prompt}'
    messages = [{"role": "user", "content": prompt}]

    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    with torch.no_grad():
        # 对 RAG 增强分支保留提示前部，避免右侧截断把检索段落裁掉。
        old_truncation_side = getattr(tokenizer, 'truncation_side', 'right')
        tokenizer.truncation_side = 'right'
        inputs = tokenizer(
            new_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max(512, args.max_seq_len - 512)
        ).to(args.device)
        tokenizer.truncation_side = old_truncation_side

        generated_ids = model.generate(
            inputs.input_ids,
            max_new_tokens=512,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            attention_mask=inputs.attention_mask,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pixel_values=pixel_values
        )

        response = sanitize_chat_response(tokenizer.decode(
            generated_ids[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        ))

        # 模型偶尔会返回替换字符或纯识别句时，使用结构化回退，保证Web不出现乱码。
        valid_chinese = sum('\u4e00' <= ch <= '\u9fff' for ch in response)
        if not response or '\ufffd' in response or valid_chinese == 0:
            cls_name = cls_name if cls_name else '未知调制'
            family_names = {
                'NS': 'Normal Signal（单点频、无脉内调制）',
                'LFM': 'Linear Frequency Modulation（线性调频）',
                'BPSK': 'Binary Phase Shift Keying（二进制相移键控）',
                'FA': 'Frequency Agile（频率敏捷）',
                'FSK': 'Frequency Shift Keying（频移键控）',
                'FS': 'Frequency Stepping（脉间频率步进）',
                'MFW': 'Step Chirp（阶梯啁啾）',
                'GWN': 'Gaussian White Noise（高斯白噪声）',
            }
            response = f'识别类别：{cls_name}，即 {family_names.get(cls_name, cls_name)}。'
            if rag_passages:
                response += '\nRAG检索摘要：' + str(rag_passages[0]['text']).strip()
        yield response


def launch_gradio_server(server_name="0.0.0.0", server_port=7860):    # server_port 7788
    global temperature, top_p
    temperature = args.temperature
    top_p = args.top_p

    import base64
    def image_to_base64(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    # logofile =
    logo_candidates = [
        # os.path.join(ROOT, 'images', 'logo.png'),
        os.path.join(ROOT, 'images', 'logo3.png'),
        os.path.join(ROOT, 'images', 'logo3.PNG'),
    ]
    logo_path = next((p for p in logo_candidates if os.path.exists(p)), None)
    image_url = image_to_base64(logo_path) if logo_path else ''
    with gr.Blocks() as demo:
        # <img src="https://www.modelscope.cn/api/v1/studio/gongjy/MiniMind/repo?Revision=master&FilePath=images%2Flogo2.png&View=true"
        #      style="height: 60px;">
        gr.HTML(f"""
            <div style="text-align: center; margin-bottom: 1rem; display: flex; align-items: center; justify-content: center;">
                <img src="data:image/png;base64,{image_url}" >
                <span style="margin: 0 0 0 1rem;font-size:40px;font-style: italic;font-weight:bold;">Hi, 我是你的调制识别小专家</span>
            </div>
            """)

        with gr.Row():
            with gr.Column(scale=3):
                def get_current_image_path(image):
                    global current_image_path
                    if image is None:
                        current_image_path = ''
                        return
                    current_image_path = image
                    return current_image_path

                with gr.Blocks() as iface:
                    with gr.Row():
                        image_input = gr.Image(type="filepath", label="选择图片", height=650)
                    image_input.change(fn=get_current_image_path, inputs=image_input)

                def update_parameters(temperature_, top_p_):
                    global temperature, top_p
                    temperature = float(temperature_)
                    top_p = float(top_p_)
                    return temperature, top_p

                with gr.Blocks() as iface_param:
                    with gr.Row():
                        temperature_slider = gr.Slider(label="Temperature", minimum=0.5, maximum=1.1, value=0.65)
                        top_p_slider = gr.Slider(label="Top-P", minimum=0.7, maximum=0.95, value=0.85)

                    temperature_slider.change(fn=update_parameters, inputs=[temperature_slider, top_p_slider])
                    top_p_slider.change(fn=update_parameters, inputs=[temperature_slider, top_p_slider])

            with gr.Column(scale=6):
                def chat_with_vlm(message, history):
                    if not message:
                        yield history + [("错误", "错误：提问不能为空。")]
                        return
                    if not current_image_path:
                        yield history + [("错误", "错误：图片不能为空。")]
                        return

                    image_html = f'<img src="gradio_api/file={current_image_path}" alt="Image" style="width:100px;height:auto;">'
                    res_generator = chat(message, current_image_path)
                    response = ''
                    for res in res_generator:
                        response += str(res)
                        response = sanitize_chat_response(response)
                        yield history + [(f"{image_html} {message}", response)]

                chatbot = gr.Chatbot(label="多模态调制识别模型", height=680)
                with gr.Row():
                    with gr.Column(scale=8):
                        message_input = gr.Textbox(
                            placeholder="请输入你的问题...",
                            show_label=False,
                            container=False
                        )
                    with gr.Column(scale=2, min_width=50):
                        submit_button = gr.Button("发送")
                submit_button.click(
                    fn=chat_with_vlm,
                    inputs=[message_input, chatbot],
                    outputs=chatbot
                )

                # # 添加示例问题
                # gr.Examples(
                #     examples=["描述一下这个图片的内容。", "画面里面有什么？", "画面里的天气怎么样？"],
                #     inputs=message_input)

        demo.launch(server_name=server_name, server_port=server_port, share=args.share)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Chat with MiniMind")
    parser.add_argument('--lora_name', default='None', type=str)
    parser.add_argument('--out_dir', default='out', type=str)
    parser.add_argument('--temperature', default=0.65, type=float)
    parser.add_argument('--top_p', default=0.85, type=float)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str)
    parser.add_argument('--hidden_size', default=512, type=int)
    parser.add_argument('--num_hidden_layers', default=8, type=int)
    parser.add_argument('--max_seq_len', default=8192, type=int)
    parser.add_argument('--use_moe', default=False, type=bool)
    parser.add_argument('--stream', default=True, type=bool)
    parser.add_argument('--load', default=1, type=int, help="0: 原生torch权重，1: transformers加载")
    parser.add_argument('--disable-rag', action='store_true', help='禁用RAG和k-NN开集门控')
    parser.add_argument('--bank', default='open_set/bank.npz', type=str)
    parser.add_argument('--tau', default=None, type=float)
    parser.add_argument('--top-k', default=3, type=int)
    parser.add_argument('--knn-k', default=1, type=int)
    parser.add_argument('--server-name', default='localhost', type=str)
    parser.add_argument('--server-port', default=7860, type=int)
    parser.add_argument('--share', action='store_true', help='启用Gradio公网分享链接')
    args = parser.parse_args()

    args.enable_rag = not args.disable_rag

    lm_config = VLMConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                          max_seq_len=args.max_seq_len, use_moe=args.use_moe)
    model, tokenizer, vision_model, preprocess = init_model(lm_config)
    init_rag_open_set()
    launch_gradio_server(server_name=args.server_name, server_port=args.server_port)
