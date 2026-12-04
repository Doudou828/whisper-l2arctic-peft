"""Finalize measured scores and render review copies once all shared decodes are complete."""
from pathlib import Path
import os,sys,subprocess,time,json,shutil
R=Path(__file__).resolve().parent
P=R/"project"
study=P/"runs/sequential-method-ranking-18781"
report=R.parent/"Whisper_Proposal_Results"
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def execute(*cmd,cwd=P):
 print("Running",Path(str(cmd[1] if cmd[0]==sys.executable and len(cmd)>1 else cmd[0])).name,flush=True)
 subprocess.run([str(c) for c in cmd],cwd=cwd,check=True)
while not (study/"deployments.json").is_file():time.sleep(45)
assert len(read(study/"deployments.json"))==4
execute(sys.executable,P/"scripts/score_sequential_method_ranking.py")
execute(sys.executable,R/"verify_archived_pooled_redecode.py")
assert read(study/"archived_pooled_redecode_audit.json")["complete"]
execute(sys.executable,P/"scripts/report_sequential_method_ranking.py","--output",report)
while not (study/"independent_prediction_audit.json").is_file() or read(study/"independent_prediction_audit.json").get("status")!="complete":time.sleep(20)
assert not read(study/"independent_prediction_audit.json")["all_distinct_evaluations"]["mismatch_counts"]
source=Path(os.environ["TEMP"])/"whisper-zh-pdf-6b203a5d59724315a99be024f9517cbe/report.html"
preview=R/"pdf-review"
execute(sys.executable,R/"layout_updated_chinese_report.py","--original",source,"--output-directory",preview)
edge=Path(os.environ["ProgramFiles(x86)"])/"Microsoft/Edge/Application/msedge.exe"
for key,count in (("ranking",2),("full",7)):
 html=preview/(key+".html");pdf=preview/(key+".pdf")
 execute(edge,"--headless=new","--disable-gpu","--no-first-run","--no-pdf-header-footer","--user-data-dir="+str(preview/("edge-"+key)),"--print-to-pdf="+str(pdf),html.as_uri())
 info=subprocess.check_output(["pdfinfo",str(pdf)],text=True,encoding="utf8",errors="replace")
 pageline=next(s for s in info.splitlines() if s.startswith("Pages:"))
 if int(pageline.split()[-1])!=count:raise RuntimeError("Unexpected page count "+pageline)
 execute("pdftoppm","-r","95","-png",pdf,preview/(key+"-page"))
print("Scores and PDFs ready for visual QA",flush=True)
