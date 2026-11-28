"""Compose Figure 3 from the source camera views and the manuscript layout."""
import argparse
import json
from pathlib import Path

from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

DATA = Path(__file__).resolve().parents[1] / 'data' / 'camera_views'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/timesbd.ttf'))
    args = parser.parse_args()
    geometry = json.loads((DATA/'layout.json').read_text(encoding='utf-8'))
    width,height = geometry['size']
    pdfmetrics.registerFont(TTFont('Figure-Times-Bold',str(args.font)))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    pdf = canvas.Canvas(str(args.output),pagesize=(width,height))
    for photo in geometry['photos']:
        x,y,w,h = photo['box']
        pdf.drawImage(ImageReader(str(DATA/photo['path'])),x,height-y-h,w,h)
    for label in geometry['labels']:
        x,y,w,h = label['box']
        pdf.setFillColorRGB(1,1,1)
        pdf.rect(x,height-y-h,w,h,fill=1,stroke=0)
        pdf.setFillColorRGB(0,0,0)
        pdf.setFont('Figure-Times-Bold',11)
        pdf.drawString(x+7.2,height-y-14.6,label['text'])
    pdf.showPage()
    pdf.save()

if __name__ == '__main__':
    main()
