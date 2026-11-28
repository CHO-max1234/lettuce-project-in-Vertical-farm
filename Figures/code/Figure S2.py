"""Render Fig. S2 with the saved panel pixels and original or English labels."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).resolve().parents[1] / 'data' / 'tracking' / 'bed60'


def font(size, bold=False):
    name = 'malgunbd.ttf' if bold else 'malgun.ttf'
    try:
        return ImageFont.truetype(str(Path('C:/Windows/Fonts') / name), size)
    except OSError:
        fallback = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        return ImageFont.truetype(fallback, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--language', choices=('ko','en'), default='ko')
    args = parser.parse_args()
    evidence = json.loads((DATA / 'case.json').read_text(encoding='utf-8'))
    with Image.open(DATA / 'archived_panels.png') as panels:
        figure = Image.new('RGB', (panels.width, panels.height + 154), '#eef4f8')
        figure.paste(panels, (0, 105))
        height = panels.height
    draw = ImageDraw.Draw(figure)
    title = ' · '.join(evidence[key] for key in ('bed', 'camera', 'datetime'))
    draw.text((22, 14), f"{title} · {evidence['point']} {evidence['slot']}", font=font(28,True), fill='#16364d')
    if args.language == 'en':
        key = 'Same raw frame. Green marks retained pixels of mask C. Pink marks omitted pixels.'
        captions = (f"A. Archived grid cell {evidence['a_fraction']:.1%}",
                    f"B. Archived mask {evidence['b_fraction']:.1%}", 'C. Reference mask')
        footer = 'A shows the archived cell boundary. Percentages use the saved C mask as their reference.'
    else:
        key = '진단 사례 · 동일 원본 좌표 · 초록 C 기준 잎 중 포함 · 분홍 C 기준 잎 중 제외'
        captions = (f"A. 1월 저장 셀 경계 {evidence['a_fraction']:.1%}",
                    f"B. 보관 마스크 {evidence['b_fraction']:.1%}", 'C. 9월 저장 마스크 기준')
        footer = 'A는 원래 개체 SEG 가중치가 없어 절단 경계만 재현했습니다. C 기준 면적은 독립 원본 잎 면적과 구분합니다.'
    draw.text((22, 53), key, font=font(17), fill='#3b5466')
    for index, label in enumerate(captions):
        draw.text((22 + index*558, 78), label, font=font(19,True), fill='#17354a')
    draw.text((22, 112 + height), footer, font=font(16), fill='#3b5466')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dpi = figure.width/(159.2/25.4)
    figure.save(args.output, dpi=(dpi,dpi))


if __name__ == '__main__':
    main()

