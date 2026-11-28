"""Export the retained Figure 1 render to a publication-sized PDF."""
import argparse
from pathlib import Path

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

SOURCE = Path(__file__).resolve().parents[1] / 'Images' / 'Figure 1.png'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--input', type=Path, default=SOURCE)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with Image.open(args.input) as source:
        width = 159.2 * 72 / 25.4
        height = width * source.height / source.width
        pdf = canvas.Canvas(str(args.output),pagesize=(width,height))
        pdf.drawImage(ImageReader(source),0,0,width,height,mask='auto')
        pdf.showPage()
        pdf.save()

if __name__ == '__main__':
    main()
