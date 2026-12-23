"""
茶叶病害识别 - Gradio 网页界面（带 Grad-CAM 可解释性）

安装：pip install gradio matplotlib
运行：python app_gradio.py
      浏览器会自动打开 http://127.0.0.1:7860 ；只在本机运行，不需要联网。

加载顺序与桌面版一致：优先 compressed_model.pth（FP16，45 MB），其次 best_model.pth。
"""
import os
import sys
import json
import time
import html
import inspect
import argparse

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')  # 不向外发送使用统计

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image
from matplotlib import colormaps
from torchvision import transforms

from models.model_utils import load_trained_model

CLASS_NAMES = [
    'Healthy leaf',
    'Tea aglae leaf spot',
    'Tea bud blight',
    'Tea cercospora scab',
    'Tea grey blight',
    'Tea leaf blight',
]

# 中文名（按英文类名直译，如有更准确的叫法可直接改这里）
ZH = {
    'Healthy leaf': '健康叶片',
    'Tea aglae leaf spot': '藻斑病',
    'Tea bud blight': '芽枯病',
    'Tea cercospora scab': '尾孢叶斑病',
    'Tea grey blight': '灰枯病',
    'Tea leaf blight': '叶枯病',
}

GENERAL = "具体用药种类与浓度请咨询当地农技人员。"
ADVICE = {
    'Healthy leaf': "- 定期巡查叶片状况\n- 保持合理的施肥与灌溉\n- 留意病虫害的早期症状",
    'Tea aglae leaf spot': "- 及时摘除病叶，减少病原\n- 改善茶园通风透光\n- 避免种植过密\n\n" + GENERAL,
    'Tea bud blight': "- 控制田间湿度，避免积水\n- 加强肥水管理，提高抗病力\n- 发病期可喷施杀菌剂\n\n" + GENERAL,
    'Tea cercospora scab': "- 清除病叶与落叶，减少侵染源\n- 改善通风，降低叶面湿度\n- 早期病斑小而分散，建议结合人工复核\n\n" + GENERAL,
    'Tea grey blight': "- 及时隔离或修剪重病枝叶，防止扩散\n- 加强肥水管理，增强树势\n- 冬季清园，减少越冬病原\n\n" + GENERAL,
    'Tea leaf blight': "- 摘除病叶并带出茶园处理\n- 避免偏施氮肥，增强树势\n- 雨季前做好预防\n\n" + GENERAL,
}

LOW_CONFIDENCE = 0.6
INPUT_SIZE = 224

# 预处理与训练时的验证/测试集完全一致（utils/data_loader.py）
NORMALIZE = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
def load_model():
    for name in ('compressed_model.pth', 'best_model.pth'):
        path = os.path.join(PROJECT_DIR, name)
        if os.path.exists(path):
            model, _ = load_trained_model(path, device='cpu')
            return model, name, os.path.getsize(path) / 1024 / 1024
    raise FileNotFoundError("找不到 compressed_model.pth 或 best_model.pth，请先训练模型或运行 model_quantization.py")


MODEL, MODEL_FILE, MODEL_MB = load_model()
TARGET_LAYER = MODEL.gradcam_target_layer()
N_PARAMS = sum(p.numel() for p in MODEL.parameters())
torch.set_grad_enabled(False)
MODEL(torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE))  # 预热：第一次推理较慢


def test_metrics():
    """读取 eval.py 生成的测试集指标（文件不存在时不显示）"""
    path = os.path.join(PROJECT_DIR, 'evaluation_report.json')
    try:
        with open(path, encoding='utf-8') as f:
            m = json.load(f).get('metrics', {})
        return m.get('accuracy'), m.get('macro_f1')
    except (OSError, ValueError):
        return None, None


def predict_with_cam(image):
    """一次前向 + 一次反向：得到 6 类概率和预测类别的 Grad-CAM"""
    model_input = image.convert('RGB').resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    x = NORMALIZE(model_input).unsqueeze(0)

    store = {}

    def hook(module, inp, out):
        out.retain_grad()
        store['act'] = out

    handle = TARGET_LAYER.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            logits = MODEL(x)
            probs = torch.softmax(logits[0].detach(), dim=0)
            idx = int(probs.argmax())
            MODEL.zero_grad(set_to_none=True)
            logits[0, idx].backward()
    finally:
        handle.remove()

    act, grad = store['act'].detach(), store['act'].grad.detach()
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(INPUT_SIZE, INPUT_SIZE), mode='bilinear', align_corners=False)[0, 0]
    cam = (cam / cam.max()).numpy() if float(cam.max()) > 0 else cam.numpy()
    MODEL.zero_grad(set_to_none=True)

    heat = colormaps['inferno'](cam)[..., :3]
    base = np.asarray(model_input, dtype=np.float32) / 255.0
    overlay = (0.5 * base + 0.5 * heat).clip(0, 1)
    return probs.tolist(), idx, model_input, Image.fromarray((overlay * 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# 页面片段
# ---------------------------------------------------------------------------
def header_html():
    acc, f1 = test_metrics()
    rows = [
        ('模型', 'ResNet-50，ImageNet 预训练后微调'),
        ('参数量', f'{N_PARAMS / 1e6:.1f} M'),
    ]
    if acc is not None:
        rows.append(('测试集准确率', f'{acc * 100:.2f}%'))
    if f1 is not None:
        rows.append(('Macro-F1', f'{f1 * 100:.2f}%'))
    rows.append(('权重', f'{MODEL_FILE}，{MODEL_MB:.1f} MB'))
    card = ''.join(f'<div class="tl-kv"><span>{k}</span><span>{html.escape(v)}</span></div>' for k, v in rows)
    return f"""
<header class="tl-head">
  <div class="tl-intro">
    <h1>茶叶病害识别</h1>
    <p>上传一张茶树叶片的照片。模型在六种叶片状况中给出判断，并用 Grad-CAM 标出它所依据的图像区域。</p>
  </div>
  <div class="tl-card">{card}</div>
</header>"""


EMPTY_PRED = """
<div class="tl-pred tl-empty">
  <p>还没有图片。</p>
  <p>上传一张叶片照片，或从下方的测试集样例中选一张。</p>
</div>"""


def prediction_html(probs, idx, ms):
    cls = CLASS_NAMES[idx]
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    bars = []
    for i in order:
        p = probs[i]
        top = ' tl-top' if i == idx else ''
        bars.append(
            f'<li class="tl-row{top}"><span class="tl-name">{ZH[CLASS_NAMES[i]]}'
            f'<small>{CLASS_NAMES[i]}</small></span>'
            f'<span class="tl-track"><span class="tl-fill" style="width:{max(p * 100, 0.4):.2f}%"></span></span>'
            f'<span class="tl-val">{p * 100:.1f}%</span></li>')
    note = ''
    if probs[idx] < LOW_CONFIDENCE:
        note = ('<p class="tl-warn">置信度低于 60%，这张图的判断不可靠。'
                '换一张对焦清晰、病斑完整入镜的照片再试。</p>')
    return f"""
<div class="tl-pred">
  <h2>{ZH[cls]}</h2>
  <p class="tl-en">{cls}</p>
  <p class="tl-conf"><b>{probs[idx] * 100:.1f}%</b><span>置信度</span></p>
  {note}
  <ol class="tl-bars">{''.join(bars)}</ol>
  <p class="tl-meta">CPU 推理与 Grad-CAM 共用时 {ms:.0f} ms</p>
</div>"""


CAPTION = """
<p class="tl-caption"><b>图 1</b>　左：上传的原图，送入模型前缩放至 224×224。右：预测类别的 Grad-CAM 热力图，
取自分类前最后一层特征图（7×7，双线性插值放大），越亮的区域对这次判断的贡献越大。</p>"""


def run(image):
    if image is None:
        return None, EMPTY_PRED, ''
    t0 = time.perf_counter()
    probs, idx, model_input, overlay = predict_with_cam(image)
    ms = (time.perf_counter() - t0) * 1000
    advice = f"**{ZH[CLASS_NAMES[idx]]}的管理建议**\n\n{ADVICE[CLASS_NAMES[idx]]}"
    return overlay, prediction_html(probs, idx, ms), advice


def example_images():
    """每个类别从测试集取一张图作为样例（测试集不存在时不显示）"""
    test_dir = os.path.join(PROJECT_DIR, 'data', 'processed', 'test')
    out = []
    for c in CLASS_NAMES:
        d = os.path.join(test_dir, c)
        if os.path.isdir(d):
            files = sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
            if files:
                out.append([os.path.join(d, files[0])])
    return out


# ---------------------------------------------------------------------------
# 样式
# ---------------------------------------------------------------------------
CSS = """
:root {
  --tl-paper: #f2f5f3;
  --tl-panel: #ffffff;
  --tl-ink: #1b2622;
  --tl-muted: #5d6b65;
  --tl-rule: #d3dbd7;
  --tl-tea: #2c5c4b;
  --tl-tea-soft: #dbe6e0;
  --tl-bar: #b9c5c0;
  --tl-warn: #8a4b14;
  --tl-serif: 'Source Serif 4', 'Source Serif Pro', 'Noto Serif SC', 'Songti SC', 'SimSun', Georgia, serif;
  --tl-sans: 'IBM Plex Sans', 'Noto Sans SC', 'Microsoft YaHei', system-ui, sans-serif;
}
.gradio-container { background: var(--tl-paper) !important; max-width: 1180px !important; font-family: var(--tl-sans); color: var(--tl-ink); }
footer { display: none !important; }

.tl-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 32px;
           padding: 8px 0 20px; border-bottom: 1px solid var(--tl-rule); margin-bottom: 8px; flex-wrap: wrap; }
.tl-intro h1 { font-family: var(--tl-serif); font-weight: 600; font-size: 34px; line-height: 1.15; margin: 0 0 8px; color: var(--tl-ink); }
.tl-intro p { margin: 0; max-width: 34em; color: var(--tl-muted); font-size: 15px; line-height: 1.6; }
.tl-card { font-size: 13px; font-variant-numeric: tabular-nums; min-width: 300px; }
.tl-kv { display: flex; justify-content: space-between; gap: 24px; padding: 4px 0; }
.tl-kv + .tl-kv { border-top: 1px solid var(--tl-rule); }
.tl-kv span:first-child { color: var(--tl-muted); white-space: nowrap; }
.tl-kv span:last-child { color: var(--tl-ink); text-align: right; }

.tl-figure { background: var(--tl-panel); border: 1px solid var(--tl-rule); border-radius: 4px; padding: 10px 10px 4px; }
.tl-caption { font-family: var(--tl-serif); font-size: 14px; line-height: 1.6; color: var(--tl-muted); margin: 6px 4px 4px; max-width: 46em; }
.tl-caption b { color: var(--tl-ink); font-weight: 600; margin-right: 2px; }

.tl-pred { background: var(--tl-panel); border: 1px solid var(--tl-rule); border-radius: 4px; padding: 20px 22px; min-height: 100%; box-sizing: border-box; }
.tl-pred h2 { font-family: var(--tl-serif); font-weight: 600; font-size: 30px; margin: 0; color: var(--tl-tea); }
.tl-en { margin: 2px 0 14px; color: var(--tl-muted); font-size: 14px; font-style: italic; font-family: var(--tl-serif); }
.tl-conf { margin: 0 0 18px; display: flex; align-items: baseline; gap: 8px; }
.tl-conf b { font-size: 26px; font-weight: 600; font-variant-numeric: tabular-nums; color: var(--tl-ink); }
.tl-conf span { color: var(--tl-muted); font-size: 13px; }
.tl-bars { list-style: none; margin: 0; padding: 0; }
.tl-row { display: grid; grid-template-columns: 8.5em 1fr 3.6em; align-items: center; gap: 10px; padding: 6px 0; border-top: 1px solid var(--tl-rule); font-size: 14px; }
.tl-name { display: flex; flex-direction: column; line-height: 1.25; color: var(--tl-ink); }
.tl-name small { color: var(--tl-muted); font-size: 11px; }
.tl-track { height: 8px; background: #edf1ef; border-radius: 1px; overflow: hidden; }
.tl-fill { display: block; height: 100%; background: var(--tl-bar); }
.tl-top .tl-fill { background: var(--tl-tea); }
.tl-top .tl-name { font-weight: 600; }
.tl-val { text-align: right; font-variant-numeric: tabular-nums; color: var(--tl-muted); }
.tl-top .tl-val { color: var(--tl-ink); font-weight: 600; }
.tl-meta { margin: 14px 0 0; color: var(--tl-muted); font-size: 12.5px; font-variant-numeric: tabular-nums; }
.tl-warn { margin: -6px 0 16px; padding: 8px 10px; border-left: 3px solid var(--tl-warn); background: #f7efe7; color: var(--tl-warn); font-size: 13.5px; line-height: 1.5; }
.tl-empty p { color: var(--tl-muted); margin: 0 0 6px; font-size: 15px; }
.tl-empty p:first-child { font-family: var(--tl-serif); font-size: 22px; color: var(--tl-ink); }

.tl-advice { font-size: 14px; }
@media (max-width: 760px) { .tl-head { align-items: flex-start; } .tl-intro h1 { font-size: 28px; } }
"""


def make_theme():
    theme = gr.themes.Base(primary_hue=gr.themes.colors.emerald, neutral_hue=gr.themes.colors.slate,
                           radius_size=gr.themes.sizes.radius_sm)
    try:
        theme = theme.set(
            body_background_fill='#f2f5f3',
            block_background_fill='#ffffff',
            block_border_color='#d3dbd7',
            block_shadow='none',
            block_label_background_fill='#ffffff',
            block_label_text_color='#5d6b65',
            body_text_color='#1b2622',
            button_primary_background_fill='#2c5c4b',
            button_primary_background_fill_hover='#24503f',
            button_primary_text_color='#ffffff',
        )
    except Exception:
        pass
    return theme


def build_ui(theme):
    # Gradio 新版把 theme / css 放在 launch()，旧版放在 Blocks()
    new_style = 'css' in inspect.signature(gr.Blocks.launch).parameters
    blocks_kwargs = {'title': '茶叶病害识别'}
    if not new_style:
        blocks_kwargs.update(theme=theme, css=CSS)

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(header_html())
        with gr.Row(equal_height=False):
            with gr.Column(scale=7):
                with gr.Group(elem_classes='tl-figure'):
                    with gr.Row():
                        image = gr.Image(type='pil', label='上传叶片照片', height=300,
                                         sources=['upload', 'clipboard'])
                        cam = gr.Image(type='pil', label='Grad-CAM 热力图', height=300, interactive=False)
                gr.HTML(CAPTION)
                examples = example_images()
                if examples:
                    gr.Examples(examples=examples, inputs=image, label='测试集样例（每类一张，点击即可识别）')
            with gr.Column(scale=5):
                pred = gr.HTML(EMPTY_PRED)
                with gr.Accordion('管理建议', open=False):
                    advice = gr.Markdown(elem_classes='tl-advice')
        image.change(run, inputs=image, outputs=[cam, pred, advice])
        gr.HTML('<p class="tl-caption">识别结果仅供参考，重要判断请结合人工检查。</p>')
    return demo, new_style


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--no-browser', action='store_true', help='不自动打开浏览器')
    args = ap.parse_args()

    theme = make_theme()
    demo, new_style = build_ui(theme)
    launch_kwargs = dict(server_name='127.0.0.1', server_port=args.port, inbrowser=not args.no_browser)
    if new_style:
        launch_kwargs.update(theme=theme, css=CSS)
    demo.launch(**launch_kwargs)


if __name__ == '__main__':
    main()
