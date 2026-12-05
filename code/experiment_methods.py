from pathlib import Path
import json, shutil, kagglehub
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib

project=OUT.parents[1]
weights=project/'adapters'
results=project/'results'
datasets=project/'data'
for folder in (weights,results,datasets,project/'notebooks'):
    folder.mkdir(parents=True,exist_ok=True)
for label,path in adapters.items():
    shutil.copytree(path,weights/label,dirs_exist_ok=True)
def saved_output(slug,version):
    return Path(kagglehub.notebook_output_download(f'akoumnazih/{slug}/versions/{version}'))
def one(root,pattern):
    files=list(root.rglob(pattern))
    assert len(files)==1,(root,pattern,files)
    return files[0]
qs=saved_output('lora-soups-mathqa-python-comparison',1)
qs=one(qs,'mathqa_python_results/frozen_manifest.json').parent
rs=saved_output('lora-soups-final-retention-evaluation',1)
rs=one(rs,'retention_results/retention_scored.jsonl').parent
hs=locate('six_way_results/evaluation/item_results.csv').parent
for label,path in [('mathqa',qs),('retention',rs),('gsm_hard',hs)]:
    shutil.copytree(path,results/'previous'/label,dirs_exist_ok=True)
hard=pd.read_csv(hs/'item_results.csv')
hard_rows=hard[hard.method.eq('base') & hard.precision.eq('fp16')].copy()
groups={'GSM-Hard':[dict(id=int(r.source_index),question=r.question,target=float(r.target)) for r in hard_rows.itertuples()]}
for task in ('GSM8K','HumanEval'):
    groups[task]=[r for r in data['examples'] if r['benchmark']==task]
groups['MathQA-Python']=json.loads((qs/'frozen_manifest.json').read_text())['rows']
assert [len(groups[x]) for x in groups]==[250,200,132,200]
(datasets/'evaluation.json').write_text(json.dumps(groups,indent=2))
shutil.copy2(manifest,datasets/manifest.name)
human=load_dataset('openai/openai_humaneval',split='test',revision=data['dataset_revisions']['openai/openai_humaneval'])
tests={r['task_id']:r for r in human}
pilot=locate('comparison_inputs/composition-pilot.ipynb')
scorer=''.join(json.loads(pilot.read_text())['cells'][4]['source'])
assert hashlib.sha256(scorer.encode()).hexdigest()=='4b5b209d38ce1e4b783d9f1a8adefca40766f8b5db6d5adb37d5bb68215c4762'
scoring={}
exec(compile(scorer,'gsm_hard_scorer','exec'),scoring)
(OUT/'gsm_hard_scorer.py').write_text(scorer)
# Fit a lightweight text router using exactly the specialist training IDs used for CAT.
fit=json.loads((bundle/'cat_fit.json').read_text())
examples=[]
for domain,version in [('math',1),('code',2)]:
    src=saved_output('lora-soups-first-run',version)
    sel=json.loads(one(src,f'{domain}_lora_pilot/selection.json').read_text())
    specs=('openai/gsm8k','main') if domain=='math' else ('iamtarun/python_code_instructions_18k_alpaca',)
    train=load_dataset(*specs,split='train',revision=sel['dataset_revision'])
    for idx in fit['indices'][domain]:
        assert idx in sel['train']
        row=train[idx]
        q=row['question'] if domain=='math' else (row['instruction']+'\n'+(row.get('input') or '')).strip()
        examples.append(dict(domain=domain,id=idx,text=q,revision=sel['dataset_revision']))
assert len(examples)==64
(datasets/'router_training.json').write_text(json.dumps(examples,indent=2))
router=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),LogisticRegression(C=4,random_state=42))
router.fit([r['text'] for r in examples],[r['domain'] for r in examples])
assert list(router.classes_)==['code','math']
(weights/'twin').mkdir(exist_ok=True);joblib.dump(router,weights/'twin/router.joblib')
states=[load_file(str(adapters[k]/'adapter_model.safetensors')) for k in ('math','code')]
configs=[json.loads((adapters[k]/'adapter_config.json').read_text()) for k in ('math','code')]
factors={'knots_ties':{},'twin':{}}
# Thin QR exposes the exact joint left basis without materializing full dense updates.
for key in sorted(k for k in states[0] if k.endswith('lora_A.weight')):
    bkey=key.replace('lora_A.weight','lora_B.weight')
    path=key.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
    bs=[s[bkey].float().cuda()*c['lora_alpha']/c['r'] for s,c in zip(states,configs)]
    aa=[s[key].float().cuda() for s in states]
    q,_=torch.linalg.qr(torch.cat(bs,dim=1),mode='reduced')
    small=[(q.T@b)@a for b,a in zip(bs,aa)]
    u,sv,vh=torch.linalg.svd(torch.cat(small,1),full_matrices=False)
    basis=q@u
    vs=list(vh.split(aa[0].shape[1],1))
    trimmed=[]
    for v in vs:
        count=max(1,round(.2*v.numel()))
        indices=v.abs().flatten().topk(count).indices
        out=torch.zeros_like(v.flatten());out[indices]=v.flatten()[indices]
        trimmed.append(out.view_as(v))
    stack=torch.stack(trimmed)
    signs=stack.sum(0).sign()
    agree=(stack.sign()==signs)&(stack!=0)
    merged=(stack*agree).sum(0)/agree.sum(0).clamp_min(1)
    def pair(label,part,b,a):
        factors[label][path+'.'+part+'B']=b.detach().cpu().contiguous()
        factors[label][path+'.'+part+'A']=a.detach().cpu().contiguous()
    pair('knots_ties','fixed',basis*sv,merged)
    pair('twin','shared',q,(small[0]+small[1])*.5)
    # For two specialists the centered residuals are exact opposites.
    delta=(small[0]-small[1])*.5
    ru,rv,rh=torch.linalg.svd(delta,full_matrices=False)
    rank=min(4,len(rv))
    pair('twin','residual',(q@ru[:,:rank])*rv[:rank],rh[:rank])
    torch.testing.assert_close((basis*sv)@((vs[0]+vs[1])*.5),q@((small[0]+small[1])*.5),atol=3e-5,rtol=1e-3)
for name,state in factors.items():
    folder=weights/name;folder.mkdir(exist_ok=True)
    save_file(state,str(folder/'updates.safetensors'))
print('Ready: joint alignment verified; router fitted; frozen items verified.',flush=True)

