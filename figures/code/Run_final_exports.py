"""Reproduce the final 22 figures from retained sources, including Figure 5 at 100 mm.

Edit the environment paths below if moving this project to another computer.
Use a new --work-root for every run. Source data and before/ are read-only.
"""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys

FIGURE_ROOT=Path(r'D:\Googledrive\양상추 분류모델\practice code_for github\figures')
PLOT_PYTHON=Path(r'C:\Users\user\anaconda3\python.exe')
IMAGE_PYTHON=Path(r'C:\Users\user\anaconda3\envs\image_env_new\python.exe')
RUNTIME=Path(r'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1104-2876-0_26.1104.2876.0_x64__3k8sg7r9htsxt\dependencies')
PDF_PYTHON=RUNTIME/'python/python.exe'
NODE=RUNTIME/'node/bin/node.exe'
PLAYWRIGHT=RUNTIME/'node/node_modules/playwright/index.mjs'
EDGE=Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
SUPPORT=Path(__file__).resolve().parent/'final_export_support'
FIGURES=['5','6','7','8','9','10','11','S1','S2','S3','S4','S5','S6','S7','S8','S10','S11']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root',type=Path,required=True,help='A NEW directory; never reuse a completed run.')
    p.add_argument('--publish',action='store_true',help='Copy verified outputs to final_figures/final_pdf.')
    p.add_argument('--dry-run',action='store_true',help='Print the commands without running them.')
    a=p.parse_args();work=a.work_root.resolve()
    env=os.environ.copy();env.update(FIGURE_FINAL_WORK=str(work),PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',
        MPLCONFIGDIR=str(work/'mplconfig'),FIGURE_PLAYWRIGHT_MODULE=str(PLAYWRIGHT),FIGURE_BROWSER_EXECUTABLE=str(EDGE))
    commands=[
        [PLOT_PYTHON,SUPPORT/'final_export.py','--work-root',work,'--pdf-python',PDF_PYTHON,'--figures',*FIGURES],
        [NODE,SUPPORT/'export_drawio.cjs'],
        [IMAGE_PYTHON,SUPPORT/'capture_figure4.py'],
        [NODE,SUPPORT/'Figure_S09_final.mjs','--output-dir',work/'S9_live'],
        [PDF_PYTHON,SUPPORT/'export_native_assets.py'],
        [PDF_PYTHON,SUPPORT/'audit_exports.py','--work-root',work],
    ]
    if a.dry_run:
        for command in commands:print(subprocess.list2cmdline([str(x) for x in command]))
        return
    work.mkdir(parents=True,exist_ok=False)
    for i,command in enumerate(commands,1):
        print(f'[{i}/{len(commands)}] {Path(command[1]).name}',flush=True)
        subprocess.run([str(x) for x in command],env=env,check=True)
    report=json.loads((work/'verification/final_export_verification.json').read_text(encoding='utf-8'))
    assert report['status']=='PASS' and report['figures']==22
    if a.publish:
        # Explicit flat destinations only. Never copy staging intermediates.
        for r in report['records']:
            for key,folder in [('pdf','final_pdf'),('png','final_figures'),('tiff','final_figures')]:
                dest=FIGURE_ROOT/folder;dest.mkdir(exist_ok=True)
                shutil.copy2(r[key],dest/Path(r[key]).name)
        dest=SUPPORT/'review';dest.mkdir(exist_ok=True)
        for name in ['figure_manifest.csv','native_photo_resolution.csv','final_export_verification.json']:
            shutil.copy2(work/'verification'/name,dest/name)
    print('Finished 22 figures. Figure 5: retained PPTX photos, 100 mm. Inspect native_photo_resolution.csv for retained photo limitations.')
if __name__=='__main__':main()
