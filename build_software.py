# -*- coding: utf-8 -*-
"""
build_software.py
=================
一键将 Zen Studio v3.0（Edge WebView2 + 纯传统六阶段引擎）打包为独立免安装 Windows 桌面软件：
  - 无需安装 Python / Conda / MATLAB，直接复用 Win10/11 原生 WebView2，体积更轻、启动更快；
  - 剔除 PyQt5 / matplotlib / pandas / pptx 等冗余重库；
  - 打包后自动清理临时 build 目录，输出至 dist/旧照片复原系统/。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_NAME = "旧照片复原系统"
DIST_DIR = os.path.join(BASE_DIR, "dist")
BUILD_DIR = os.path.join(BASE_DIR, "build")
ICON_PATH = os.path.join(BASE_DIR, "assets", "app_icon.ico")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
WEB_UI_DIR = os.path.join(BASE_DIR, "web_ui")
PROMPTS_DIR = os.path.join(BASE_DIR, "agent_prompts")
RAG_DIR = os.path.join(BASE_DIR, "rag_knowledge")


EXCLUDE_NAMES = {"agent_config.json", "__pycache__", "EBWebView"}
EXCLUDE_DIRS = {"logs", "__pycache__", "EBWebView"}


def create_clean_zip(app_dir: str, zip_path: str) -> str:
    """
    将独立软件目录打包为纯净免安装压缩包：
      - 自动排除 agent_config.json（杜绝个人 API Key 泄露）、logs/ 运行轨迹与临时缓存；
      - 压缩包内保留顶层目录 `旧照片复原系统/`，解压后直接双击 .exe 即可运行。
    """
    if os.path.exists(zip_path):
        os.remove(zip_path)
    top_folder = os.path.basename(os.path.normpath(app_dir))
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(app_dir):
            dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
            rel_root = os.path.relpath(root, app_dir)
            for fname in files:
                if fname in EXCLUDE_NAMES or fname.endswith((".log", ".tmp", ".jsonl")):
                    continue
                full_p = os.path.join(root, fname)
                arc_rel = fname if rel_root == "." else os.path.join(rel_root, fname)
                arcname = os.path.join(top_folder, arc_rel).replace("\\", "/")
                zf.write(full_p, arcname)
                file_count += 1
    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"纯净压缩包已生成: {zip_path} ({file_count} 个文件, {size_mb:.1f} MB，已剔除 API 密钥与运行日志)")
    return zip_path


def main():
    target_dir_name = APP_NAME
    if "--dir-name" in sys.argv:
        idx = sys.argv.index("--dir-name")
        if idx + 1 < len(sys.argv):
            target_dir_name = sys.argv[idx + 1]

    out_app_dir = os.path.join(DIST_DIR, target_dir_name)
    zip_path = os.path.join(DIST_DIR, f"{target_dir_name}_纯净免安装版.zip")

    if "--zip-only" in sys.argv:
        if not os.path.isdir(out_app_dir):
            raise FileNotFoundError(f"未找到已打包目录: {out_app_dir}")
        create_clean_zip(out_app_dir, zip_path)
        return

    subprocess.run([sys.executable, os.path.join(BASE_DIR, "make_app_icon.py")], check=True)
    saved_cfg_bytes = None
    for cand_cfg in (
        os.path.join(out_app_dir, "agent_config.json"),
        os.path.join(DIST_DIR, APP_NAME, "agent_config.json"),
        os.path.join(DIST_DIR, f"{APP_NAME}_v3.1", "agent_config.json"),
    ):
        if os.path.exists(cand_cfg):
            with open(cand_cfg, "rb") as f:
                saved_cfg_bytes = f.read()
            break
    if os.path.exists(out_app_dir):
        shutil.rmtree(out_app_dir)

    # 将 Conda 的 Library\bin 置于 PATH 最前并显式打包 OpenSSL/压缩库 DLL，
    # 彻底避免 PyInstaller 误拾取系统中 MATLAB/Git 的不兼容版本 libssl-3-x64.dll
    conda_lib_bin = os.path.join(sys.prefix, "Library", "bin")
    env = os.environ.copy()
    extra_binaries = []
    if os.path.isdir(conda_lib_bin):
        env["PATH"] = conda_lib_bin + os.pathsep + env.get("PATH", "")
        for dll_name in ("libssl-3-x64.dll", "libcrypto-3-x64.dll", "libexpat.dll", "libbz2.dll", "liblzma.dll"):
            dll_p = os.path.join(conda_lib_bin, dll_name)
            if os.path.exists(dll_p):
                extra_binaries.append(f"--add-binary={dll_p};.")

    dist_stage_dir = DIST_DIR if target_dir_name == APP_NAME else os.path.join(BUILD_DIR, "_dist_stage")
    os.makedirs(dist_stage_dir, exist_ok=True)
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        f"--name={APP_NAME}",
        f"--icon={ICON_PATH}",
        f"--distpath={dist_stage_dir}",
        f"--workpath={BUILD_DIR}",
        f"--specpath={BASE_DIR}",
        f"--add-data={ASSETS_DIR};assets",
        f"--add-data={WEB_UI_DIR};web_ui",
        f"--add-data={PROMPTS_DIR};agent_prompts",
        f"--add-data={RAG_DIR};rag_knowledge",
        *extra_binaries,
        "--collect-data=webview",
        "--collect-binaries=webview",
        "--collect-all=pythonnet",
        "--collect-all=clr_loader",
        "--hidden-import=openai",
        "--hidden-import=httpx2",
        "--hidden-import=anyio",
        "--hidden-import=sniffio",
        "--hidden-import=pydantic",
        "--hidden-import=jiter",
        "--hidden-import=webview.platforms.edgechromium",
        "--hidden-import=webview.platforms.winforms",
        "--hidden-import=webview.platforms.mshtml",
        "--hidden-import=webview.http",
        "--hidden-import=webview.guilib",
        "--hidden-import=clr",
        "--hidden-import=bottle",
        "--hidden-import=proxy_tools",
        "--hidden-import=PIL.ImageGrab",
        "--exclude-module=webview.platforms.android",
        "--exclude-module=webview.platforms.cocoa",
        "--exclude-module=webview.platforms.gtk",
        "--exclude-module=webview.platforms.qt",
        "--hidden-import=skimage.color",
        "--hidden-import=skimage.metrics",
        "--hidden-import=skimage.measure",
        "--hidden-import=skimage.restoration",
        "--hidden-import=skimage.restoration._denoise",
        "--hidden-import=skimage.restoration.deconvolution",
        "--hidden-import=scipy._cyutility",
        "--hidden-import=scipy.special._cdflib",
        "--hidden-import=scipy.ndimage",
        "--hidden-import=pywt",
        # 剔除 v3.0 不再需要的 PyQt5 及文档/绘图表依赖
        "--exclude-module=PyQt5",
        "--exclude-module=matplotlib",
        "--exclude-module=pandas",
        "--exclude-module=pptx",
        "--exclude-module=lxml",
        "--exclude-module=xlsxwriter",
        "--exclude-module=tkinter",
        "--exclude-module=pytest",
        "--exclude-module=IPython",
        os.path.join(BASE_DIR, "app_studio.py"),
    ]
    print("开始执行 PyInstaller 打包（Zen Studio v3.1）...")
    subprocess.run(cmd, env=env, check=True)

    built_dir = os.path.join(dist_stage_dir, APP_NAME)
    if target_dir_name != APP_NAME:
        shutil.move(built_dir, out_app_dir)

    readme_txt = os.path.join(out_app_dir, "00_软件使用说明.txt")
    with open(readme_txt, "w", encoding="utf-8") as f:
        f.write(
            "旧照片复原工作台（v3.1 极简亮白 + 通用多模型 4-Agent 独立免安装版）\n"
            "===================================================================\n\n"
            "【如何运行】\n"
            "1. 本目录为绿色免安装独立软件，直接双击“旧照片复原系统.exe”即可启动（请勿将 .exe 移出 _internal 所在目录）。\n"
            "2. 支持直接将本地旧照片拖拽进画布，或点击左上角“导入照片”打开。\n\n"
            "【快捷操作与功能亮点】\n"
            "1. 极简 Polar Light 亮白界面，顶部中央支持一键切换“拉帘 / 并排 / 放大（2.5× 同步放大镜）”三种检视模式。\n"
            "2. 任意模式下按住键盘【空格键 Space】可瞬时预览原始受损图，松开即恢复修复结果。\n"
            "3. 右侧栏支持“手动精调”与“Agent 助手”双模式切换：\n"
            "   - 手动精调：六阶段纯传统数字图像处理模块，支持自由开关与高级算法/手动画笔掩膜控制。\n"
            "   - Agent 助手：点击“API 设置”选择任意 OpenAI 兼容模型平台（DeepSeek / 通义千问 / 智谱 GLM / Kimi / 豆包 / SiliconFlow / OpenAI / Gemini / 本地 Ollama 等），填入 Key（Ollama 免 Key）并测试连通性后，即可用自然语言驱动“主控→诊断→RAG 规划→评价反思回滚”4-Agent 闭环自主修复。\n"
            "   - 可选 Stage 7 局部 AI 语义精修（默认关闭）：针对多线划痕交叉覆盖五官等传统插值极限区域，可在“API 设置”中配置兼容图像编辑接口，仅对受损局部（或手动画笔圈选区）补绘像素并通过泊松融合无缝回贴，非掩膜区 100% 保持纯传统像素。\n"
            "4. 点击画布底部悬浮指标胶囊或右上角“评测与日志”，可滑出完整客观评测表、定量诊断 JSON 与 Agent 工具轨迹。\n"
        )

    if saved_cfg_bytes is not None:
        with open(os.path.join(out_app_dir, "agent_config.json"), "wb") as f:
            f.write(saved_cfg_bytes)
        print("已自动保留原有的 agent_config.json（DeepSeek/局部精修 API 配置无需重填）")

    if os.path.exists(BUILD_DIR):
        shutil.rmtree(BUILD_DIR, ignore_errors=True)

    # 始终额外生成一个不含个人 API Key 与日志的纯净免安装压缩包，方便直接分发/提交
    create_clean_zip(out_app_dir, zip_path)

    exe_path = os.path.join(out_app_dir, f"{APP_NAME}.exe")
    print(f"\n打包完成！独立软件位于: {exe_path}")


if __name__ == "__main__":
    main()
