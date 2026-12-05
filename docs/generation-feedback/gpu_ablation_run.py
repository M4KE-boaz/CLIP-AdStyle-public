import os, sys, json, time, subprocess, traceback
from pathlib import Path
from dataclasses import asdict
sys.path.insert(0,str(Path.cwd()/'src'))
import torch
from PIL import Image
from adstyle.generation.composite import prepare_product
from adstyle.generation.pipeline import generate_ad, save_result
from adstyle.generation.sd_inpaint import SDInpaintBackend
from adstyle.generation.ip_adapter import IPAdapterConfig
from adstyle.generation.types import CanvasConfig, GenerationOptions
base=Path.home()/'workspaces/clip-adstyle-train'
out=Path('results/gpu-feedback-five-products');out.mkdir(parents=True,exist_ok=False)
free,total=torch.cuda.mem_get_info()
report={'status':'RUNNING','free_bytes_at_start':free,'total_bytes':total,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'cases':[], 'input_source':'org/add/evaluation-metrics eval/products; not original five feedback samples'}
def write(): (out/'report.json').write_text(json.dumps(report,indent=2))
write()
# Bound this test to currently free memory minus 512 MiB; never terminate existing jobs.
budget=max(0,free-512*1024**2)
torch.cuda.set_per_process_memory_fraction(budget/total)
report['allocator_limit_bytes']=budget
backend=SDInpaintBackend(base/'checkpoints/sd15-inpainting',revision='8a4288a76071f7280aedbdb3253bdb9e9d5d84bb',allow_real=True,ip_config=IPAdapterConfig(base/'checkpoints/ip-adapter','018e402774aeeddd60609b4ecdb7e298259dc729'))
reference=base/'data/raw/bg60k_imgs_4/32904.png'
report['reference_path']=str(reference)
try:
 products = [
  ('cosmetic','rush_hair_essence-removebg-preview.png','Cosmetic product on a beige stone surface with warm natural window lighting'),
  ('bag','adidas_bag-removebg-preview.png','Sports bag on an outdoor stone platform with natural daylight'),
  ('cooker','cuckoo-removebg-preview.png','Kitchen appliance on a clean kitchen counter with soft natural window lighting'),
  ('boots','short_boots-removebg-preview.png','Boots on a stone floor with soft natural outdoor lighting'),
  ('tumbler','stanley_yellow-removebg-preview.png','Tumbler on a wooden table with soft natural outdoor lighting')]
 for name, filename, prompt in products:
  product=Image.open(Path('eval/products')/filename).convert('RGBA')
  for stage in range(4):
   canvas_config=CanvasConfig(product_scale=.55 if stage else .65,center_xy=(.5,.58 if stage else .5),feather_radius=1.5 if stage==3 else 0)
   canvas=prepare_product(product,canvas_config)
   options=GenerationOptions(mode='text_only',device='cuda',dtype='float16',enhance_prompt=stage>=2,steps=20,seed=42)
   result=generate_ad(canvas,None,prompt,options,backend=backend)
   save_result(result,canvas,out/f'{name}-stage{stage}')
   report['cases'].append({'product':name,'stage':stage,'canvas_config':asdict(canvas_config),'status':result.status,'metadata':result.metadata})
   write()
   if result.status!='REAL': raise RuntimeError('Generation failed; stop bounded test')
 report['cases'].append({'mode':'reference','status':'BLOCKED','reason':'Available VRAM insufficient; existing other-project vLLM workload left running'})
 report['status']='COMPLETED_WITH_BLOCKS' if any(x['status']=='BLOCKED' for x in report['cases']) else 'PASS'
except Exception as exc:
 report['status']='FAILED';report['error']=str(exc);report['traceback']=traceback.format_exc()
finally:
 backend.close();report['memory_after_close']=list(torch.cuda.mem_get_info());write()
print(report['status'],len(report['cases']))
