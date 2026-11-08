"""Re-export final manuscript figures from retained plotting code and data.

Presentation changes only. The reference images in before/ are never modified.
Run with the original plotting environment (Matplotlib 3.10.6).
"""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, types

FIGURE_ROOT = Path(r'D:\Googledrive\양상추 분류모델\practice code_for github\figures')
PDF_PYTHON = Path(r'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1104-2876-0_26.1104.2876.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe')
WORK_ROOT = Path(os.environ.get('FIGURE_FINAL_WORK', Path(__file__).resolve().parents[1] / 'work'))
sys.dont_write_bytecode = True

# Number: source script, reference asset, final stem, paper width in mm, artwork kind.
SPECS = {
 '5':('Figure_05.py','Figure 5.png','Figure 5',100.0,'mixed'),
 '6':('Figure_06.py','Figure 6.png','Figure 6',149.4,'mixed'),
 '7':('Figure_07_mm2 ver.py','Figure 7_mm2 ver.png','Figure 7',159.2,'line'),
 '8':('Figure_08_mm2 ver.py','Figure 8_mm2 ver.png','Figure 8',159.2,'mixed'),
 '9':('Figure_09.py','Figure 9.png','Figure 9',159.2,'line'),
 '10':('Figure_10.py','Figure_10_final.png','Figure 10',159.2,'line'),
 '11':('Figure_11.py','Figure 11.png','Figure 11',140.6,'line'),
 'S1':('Figure_S01.py','FigS1.png','FigS1',158.3,'line'),
 'S2':('Figure_S02.py','FigS2_learning_curves.png','FigS2_learning_curves',149.7,'line'),
 'S3':('Figure_S03.py','FigS3_error_examples.png','FigS3_error_examples',154.9,'mixed'),
 'S4':('Figure_S04.py','FigS4_.png','FigS4',153.0,'line'),
 'S5':('Figure_S05.py','FigS5_mm2.png','FigS5',159.2,'line'),
 'S6':('Figure_S06.py','FigS6_.png','FigS6',150.7,'line'),
 'S7':('Figure_S07.py','FigS7_.png','FigS7',159.2,'line'),
 'S8':('Figure_S08.py','FigS8.png','FigS8',159.2,'line'),
 'S10':('Figure_S10_mm2 ver.py','FigS10_mm2 ver.png','FigS10',159.2,'mixed'),
 'S11':('Figure_S11_mm2 ver.py','FigS11_mm2 ver.png','FigS11',159.2,'mixed'),
}

LABELS_10 = {
 'pred_weight_cnn':'CNN-predicted\nfresh weight',
 'cnn_pred_weight_current':'CNN_pred_weight\n_current',
 'history_max_lead_days':'History max lead\ndays',
 'history_days_span':'History duration\ndays',
 'ec_penalty':'Daily average EC',
 'days_since_stage1_first':'Days since stage1\nfirst',
 'days_since_stage2_first':'Days since stage2\nfirst',
 'history_n_obs':'History n obs',
 'effective_gdd_cum':'Cumulative\ncapped GDD',
 'water_air_gap_day':'Daytime water–air\ntemperature difference',
 'perimeter_px_history_mean':'Perimeter\nhistory mean',
 'water_air_gap_day_abs':'Absolute daytime water–air\ntemperature difference',
 'cnn_pred_weight_delta_7d':'CNN_pred_weight\n_delta_7d',
}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_plot_module(number, root):
    p=root/'code'/SPECS[number][0]
    source=p.read_text(encoding='utf-8-sig')
    # Do not import/execute the script entrypoint or refit anything.
    if number=='6':
        old="'panel': chr(65+stage)"
        assert old in source
        source=source.replace(old,"'panel': chr(97+stage)")
    if number=='10':
        old="labels = ['\\n'.join(textwrap.wrap(r['feature'].replace('_',' '),width=18,break_long_words=False)) for r in top]"
        assert old in source
        source=source.replace(old,"labels = [LABELS_10[r['feature']] for r in top]")
        source=source.replace("left=.075,right=.985,bottom=.36,top=.95","left=.065,right=.985,bottom=.34,top=.95")
        source=source.replace("fontsize=14)","fontsize=11)")
        source=source.replace("fontsize=14,color=", "fontsize=9,color=")
    if number=='S4':
        source=source.replace('(d)  Water-air temperature gap','(d)  Daytime water–air\\ntemperature difference')
    if number=='9':
        source=source.replace("im=ax.imshow(z,cmap='Blues',vmin=0,vmax=100)","im=ax.pcolormesh(np.arange(6)-.5,np.arange(6)-.5,z,cmap='Blues',vmin=0,vmax=100,shading='flat');ax.set_xlim(-.5,4.5);ax.set_ylim(4.5,-.5);ax.set_aspect('equal')")
    if number=='S5':
        # The reviewed before/FigS5_mm2.png is the wider mm² version.
        source=source.replace('figsize=(WIDTH_IN, 3.2)','figsize=(8.7, 3.9)')
        source=source.replace('left=.12, right=.985, bottom=.20, top=.80, wspace=.30','left=.105, right=.985, bottom=.20, top=.80, wspace=.28')
        source=source.replace('q25, med, q75 = (data[f"{metric}_{suffix}_display"].to_numpy(float) for suffix in ["q25", "median", "q75"])','q25, med, q75 = (data[f"{metric}_{suffix}_display"].to_numpy(float) * 100.0 for suffix in ["q25", "median", "q75"])')
        source=source.replace('Projected-area change rate\\n(cm²/day)','Projected-area change rate\\n(mm²/day)')
        source=source.replace('"font.size": 9, "axes.labelsize": 9','"font.size": 10.875, "axes.labelsize": 10.875')
        source=source.replace('"xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8','"xtick.labelsize": 9.6667, "ytick.labelsize": 9.6667, "legend.fontsize": 9.6667')
        source=source.replace('fontsize=10, fontweight="bold"','fontsize=12.0833, fontweight="bold"')
        source=source.replace('markersize=2,','markersize=2.4167,').replace('markersize=3,','markersize=3.625,')
        source=source.replace('"lines.linewidth": 1.35','"lines.linewidth": 1.63125')
    name='final_plot_'+number
    module=types.ModuleType(name);module.__file__=str(p);module.LABELS_10=LABELS_10
    sys.modules[name]=module
    sys.path.insert(0,str(root/'code'))
    exec(compile(source,str(p),'exec'),module.__dict__)
    return module,source

def export_one(number, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from PIL import Image
    script,ref,stem,width,kind=SPECS[number]
    work=args.work_root/number
    work.mkdir(parents=True,exist_ok=True)
    reference=args.root/'before'/ref
    baseline_hash=sha(reference)
    module,source=load_plot_module(number,args.root)
    original_save=Figure.savefig
    exports=[]
    def save(self,fname,*a,**kw):
        # Keep photograph axes, heatmap cells and all reference lines intact.
        for ax in self.axes:
            ax.grid(False,which='both',axis='both')
            for collection in ax.collections:collection.set_rasterized(False)
        matplotlib.rcParams['pdf.fonttype']=42
        matplotlib.rcParams['ps.fonttype']=42
        if str(fname).lower().endswith('.png') and not exports:
            raw=work/(stem+'_design.pdf')
            pdfkw={k:v for k,v in kw.items() if k not in ['metadata','format']}
            pdfkw['metadata']={'Title':stem,'Subject':'Presentation-only final figure export; retained data and analysis'}
            original_save(self,raw,**pdfkw)
            text=[t.get_text() for t in self.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
            axes=[]
            for ax in self.axes:
                axes.append(dict(position=list(ax.get_position().bounds),xlim=list(ax.get_xlim()),ylim=list(ax.get_ylim()),
                    xgrid_visible=any(t.get_visible() for t in ax.get_xgridlines()),ygrid_visible=any(t.get_visible() for t in ax.get_ygridlines())))
            exports.append(dict(design_pdf=str(raw),design_size_inches=list(self.get_size_inches()),text=text,axes=axes))
        return original_save(self,fname,*a,**kw)
    Figure.savefig=save
    try:
        if number=='S5' and (work/'FigS5_daily_summary.csv').exists():
            module.paper_style()
            summary=module.pd.read_csv(work/'FigS5_daily_summary.csv',parse_dates=['date'])
            module.draw_history(summary,'area',work/'FigS5.png')
        elif number=='S4':
            frame=module.load_daily(args.root/'code/Figure_S04_daily.csv')
            module.plot_daily(frame,work/'FigS4.png')
        else:
            sys.argv=[str(args.root/'code'/script),'--output-dir',str(work)]
            module.main()
    finally:
        Figure.savefig=original_save
        plt.close('all')
    assert exports,number
    assert sha(reference)==baseline_hash,'Reference image changed'
    with Image.open(reference) as im:reference_size=list(im.size)
    record=dict(number=number,stem=stem,source_script=str(args.root/'code'/script),source_script_sha256=sha(args.root/'code'/script),
        reference=str(reference),reference_sha256=baseline_hash,reference_pixels=reference_size,
        width_mm=width,kind=kind,dpi=1000 if kind=='line' else 500,
        changes=['Remove background grid','Embed PDF fonts','Export at actual manuscript placement width'],
        export=exports[0],status='DESIGN_EXPORTED')
    if number=='6':record['changes'].append('Lowercase panel labels (a)-(e)')
    (work/'export_record.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DESIGN_EXPORTED',number,flush=True)
    helper=Path(__file__).with_name('finish_exports.py')
    subprocess.run([str(args.pdf_python),str(helper),'--record',str(work/'export_record.json'),'--output-root',str(args.work_root)],check=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=FIGURE_ROOT)
    parser.add_argument('--work-root',type=Path,default=WORK_ROOT)
    parser.add_argument('--pdf-python',type=Path,default=PDF_PYTHON)
    parser.add_argument('--figures',nargs='+',required=True,choices=list(SPECS))
    args=parser.parse_args()
    for number in args.figures:export_one(number,args)

if __name__=='__main__':main()
