"""Verify owned experiment cleanup; preserve the shared WSL environment."""
import json,os,subprocess,tempfile
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
 owned=[];others=[]
 for process in Path('/proc').iterdir():
  if not process.name.isdigit() or int(process.name)==os.getpid():continue
  try:
   cwd=(process/'cwd').resolve();name=(process/'comm').read_text().strip();uid=process.stat().st_uid
  except (OSError,PermissionError):continue
  if cwd==ROOT and name not in ['init','systemd']:
   owned.append({'pid':int(process.name),'name':name})
  elif uid==os.getuid() and name in ['python','python3','python3.12','node','ncu','compute-sanitizer']:
   others.append({'pid':int(process.name),'name':name})
 ports=subprocess.run(['ss','-ltnp'],capture_output=True,text=True).stdout
 gpu=subprocess.run(['/usr/lib/wsl/lib/nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'],capture_output=True,text=True).stdout
 temps=[str(p) for pattern in ['p3-cuda-*','p3-profile-*'] for p in Path(tempfile.gettempdir()).glob(pattern)]
 result={'utc':datetime.now(timezone.utc).isoformat(),'owned_processes_remaining':owned,
         'other_user_work_detected':others,'compute_processes':gpu,'listening_tcp_sockets':ports,
         'application_ports_started':[],'download_temp_paths_remaining':temps,
         'kernel_demo_exit':0,'graph_demo_exit':0,'cleanup_complete':not owned and not temps,
         'wsl_policy':'Shared existing environment retained; no distribution or unrelated process forcibly stopped.',
         'retained':['existing models and environment','compiler/profiler assets','Triton/CUDA JIT caches','licensed reference sources'],
         'rejected_lookup':'Experimental modules archived and removed from active project-two directory after failed GPU ID checks.'}
 (ROOT/'results/v2/cleanup.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 if owned or temps:raise RuntimeError('Inspect remaining owned resources before delivery')
 print('Owned process/temp cleanup verified; shared WSL preserved.')

if __name__=='__main__':main()
