# -*- coding: utf-8 -*-
"""生成 Windows 桌面软件多分辨率自定义图标 assets/app_icon.ico 与 app_icon.png。"""
import os
from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)


def create_icon():
    size = 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # 圆角深青蓝背景底座
    d.rounded_rectangle([24, 24, 488, 488], radius=96, fill=(15, 76, 92, 255))
    # 内边框高光
    d.rounded_rectangle([38, 38, 474, 474], radius=84, outline=(56, 189, 248, 120), width=6)

    # 照片白卡框
    d.rounded_rectangle([88, 108, 424, 396], radius=24, fill=(248, 250, 252, 255))

    # 左半部分：旧照片泛黄暖色调 + 划痕纹理
    d.rectangle([110, 130, 256, 336], fill=(214, 184, 124, 255))
    d.polygon([(110, 336), (178, 224), (256, 312), (256, 336)], fill=(150, 120, 74, 255))
    d.line([(125, 145), (218, 325)], fill=(250, 246, 232, 235), width=7)
    d.line([(230, 155), (145, 295)], fill=(75, 55, 35, 220), width=5)

    # 右半部分：修复后清澈蓝天与翠绿山峦
    d.rectangle([256, 130, 402, 336], fill=(56, 189, 248, 255))
    d.ellipse([328, 152, 378, 202], fill=(254, 240, 138, 255))
    d.polygon([(256, 312), (326, 210), (402, 298), (402, 336), (256, 336)], fill=(21, 128, 61, 255))
    d.polygon([(256, 336), (294, 260), (355, 336)], fill=(22, 163, 74, 255))

    # 中间修复分割扫描线（亮青色）
    d.rectangle([252, 118, 260, 348], fill=(15, 118, 110, 255))
    # 分割线上的魔法星芒符号
    cx, cy = 256, 234
    d.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=(255, 255, 255, 255), outline=(15, 118, 110, 255), width=6)
    d.polygon([(cx, cy - 14), (cx + 12, cy), (cx, cy + 14), (cx - 12, cy)], fill=(29, 78, 216, 255))

    # 底部拍立得装饰条
    d.rounded_rectangle([140, 356, 372, 376], radius=10, fill=(203, 213, 225, 255))

    png_path = os.path.join(ASSETS_DIR, "app_icon.png")
    ico_path = os.path.join(ASSETS_DIR, "app_icon.ico")
    img.save(png_path, "PNG")
    img.save(ico_path, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print("Icon generated:", ico_path)


if __name__ == "__main__":
    create_icon()
