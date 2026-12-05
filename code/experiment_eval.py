prompts['GSM-Hard']='\n\nWrite a short Python program that computes and prints the numeric answer. Return only the Python code.'
prompts['MathQA-Python']='\n\nWrite a short Python program that computes the numerical result and assigns it to a variable named answer. Return only Python code.'
costs=[]
records=[]
def grade(task,response,row):
    if task=='GSM-Hard':
        return scoring['score'](response,row['target'],'composition')
    if task=='GSM8K':
        ok,status=score_math(response,row['target'])
    else:
        spec=tests[row['id']] if task=='HumanEval' else test_spec(row['target'])
        status=check(candidate(response,spec),spec)
        ok=status=='passed'
    return dict(correct=ok,status=status)

for prec in ('fp16','nf4'):
    kw={} if prec=='fp16' else dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=False))
    raw=AutoModelForCausalLM.from_pretrained(snapshot,dtype=torch.float16,attn_implementation='sdpa',device_map={'':0},**kw).eval()
    for method,state in factors.items():
        hooks=[]
        dev={k:v.cuda().half() for k,v in state.items()}
        def hook_for(path):
            def apply_update(module,args,output):
                x=args[0]
                def apply(part):
                    return F.linear(F.linear(x,dev[path+'.'+part+'A']),dev[path+'.'+part+'B'])
                if method=='knots_ties':
                    return output+apply('fixed').to(output.dtype)
                return output+(apply('shared')+route*apply('residual')).to(output.dtype)
            return apply_update
        for path in sorted({k.rsplit('.',1)[0] for k in dev}):
            hooks.append(raw.get_submodule(path).register_forward_hook(hook_for(path)))
        for task,rows in groups.items():
            folder=results/'new'/task/prec;folder.mkdir(parents=True,exist_ok=True)
            start=time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            generated_tokens=0
            with (folder/(method+'.jsonl')).open('w') as stream:
                for i in range(0,len(rows),8):
                    batch=rows[i:i+8]
                    questions=[r['question'] for r in batch]
                    texts=[prompts[task]+q if task=='HumanEval' else q+prompts[task] for q in questions]
                    p=router.predict_proba(questions)[:,1] if method=='twin' else np.full(len(batch),.5)
                    route=torch.as_tensor(2*p-1,device='cuda',dtype=torch.float16).reshape(-1,1,1)
                    tokens=tok([tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,add_generation_prompt=True) for t in texts],return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
                    with torch.inference_mode():
                        generated=raw.generate(**tokens,do_sample=False,max_new_tokens=512,pad_token_id=tok.eos_token_id,use_cache=True)
                    for j,(row,ids) in enumerate(zip(batch,generated[:,tokens.input_ids.shape[1]:])):
                        response=tok.decode(ids,skip_special_tokens=True)
                        generated_tokens+=int((ids!=tok.eos_token_id).sum().item())
                        rec=dict(task=task,id=row['id'],precision=prec,method=method,response=response,**grade(task,response,row))
                        if method=='twin':rec['math_probability']=float(p[j])
                        records.append(rec);stream.write(json.dumps(rec)+'\n')
                    stream.flush()
            seconds=time.perf_counter()-start
            costs.append(dict(task=task,method=method,precision=prec,n=len(rows),end_to_end_seconds=seconds,output_tokens_excluding_eos=generated_tokens,peak_allocated_bytes=torch.cuda.max_memory_allocated(),deployed_adapter_bytes=sum(x.stat().st_size for x in (weights/method).iterdir() if x.is_file())))
            pd.DataFrame(costs).to_csv(results/'new_resource_costs.csv',index=False)
            print('SCORED',prec,method,task,sum(r['correct'] for r in records[-len(rows):]),'/',len(rows),flush=True)
        for hook in hooks:hook.remove()
        del dev
    del raw;gc.collect();torch.cuda.empty_cache()

previous=pd.read_json(rs/'retention_scored.jsonl',lines=True)
previous=pd.concat([previous,hard.assign(task='GSM-Hard',id=hard.source_index)])
for prec in ('fp16','nf4'):
    for method in methods:
        f=pd.read_json(qs/f'{prec}_{method}.jsonl',lines=True)
        previous=pd.concat([previous,f.assign(task='MathQA-Python')])
columns=['task','precision','method','id','correct']
full=pd.concat([previous[columns],pd.DataFrame(records)[columns]],ignore_index=True)
full['id']=full.id.astype(str)
assert not full.duplicated(columns[:4]).any()
summary=[];paired=[]
for (task,prec),g in full.groupby(['task','precision']):
    table=g.pivot(index='id',columns='method',values='correct')
    assert table.shape==(len(groups[task]),8) and table.notna().all().all()
    table=table.astype(int)
    draws=np.random.default_rng(42).integers(len(table),size=(10000,len(table)))
    for m in table:
        summary.append(dict(benchmark=task,precision=prec,method=m,correct=int(table[m].sum()),total=len(table),percent=100*table[m].mean()))
    for m in factors:
        for other in table:
            if other==m:continue
            d=(table[m]-table[other]).to_numpy()
            lo,hi=np.quantile(d[draws].mean(1)*100,[.025,.975])
            paired.append(dict(benchmark=task,precision=prec,method=m,comparator=other,gains=int((d==1).sum()),losses=int((d==-1).sum()),difference_pp=d.mean()*100,ci_low=lo,ci_high=hi))
pd.DataFrame(summary).to_csv(results/'all_scores.csv',index=False)
pd.DataFrame(paired).to_csv(results/'paired_comparisons.csv',index=False)
full.to_csv(results/'item_scores.csv',index=False)
shutil.copy2(bundle/'merge_report.json',weights/'merge_report.json')
shutil.copy2(bundle/'cat_fit.json',weights/'cat_fit.json')
shutil.copy2(joint/'training_report.json',weights/'joint_training.json')
(datasets/'humaneval_tests.json').write_text(json.dumps({r['id']:tests[r['id']] for r in groups['HumanEval']}))
(project/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
(project/'START_HERE.md').write_text("""# Advanced LLM · Math and code adapter composition

Open **results/all_scores.csv** for the eight methods on four benchmarks at both precisions. The percentages use the same held-out item IDs within each benchmark.

| Location | What to open it for |
|---|---|
| results/paired_comparisons.csv | Question-level gains, losses and paired 95% bootstrap intervals |
| results/new/ | Generated answers, scores and Twin routing probabilities by benchmark and precision |
| results/previous/ | Original six-method scores, outputs and measured resource costs |
| results/new_resource_costs.csv | End-to-end evaluation time including scoring, peak allocated memory and adapter bytes |
| data/ | Frozen questions, benchmark manifests, router fitting examples and HumanEval reference tests |
| adapters/ | Trained specialists, joint control, equal-weight, CAT, KnOTS-TIES and Twin-style parameters |
| notebooks/ | Training, evaluation and experiment source |
| code/ | Reusable experiment source and scoring functions |
| environment.txt | Packages installed for the extension run |

## Design choices

KnOTS-TIES uses a layer-wise joint left SVD, 20% magnitude retention in each aligned right factor, sign election and disjoint mean, at unit merge scale. Twin-style routing uses the equal-weight shared update and opposite rank-four truncated residuals. A TF-IDF logistic router predicts a math probability from the raw question, fitted on the same 64 source training examples used for CAT. This is a lightweight project adaptation of Twin-Merging. Identical frozen weights serve both precisions. The new resource timings include scoring and must be compared only with measurements of the same scope.

## Reproduction

The extension notebook expects the original three Kaggle input mounts listed on the MathQA notebook and reads version 1 outputs of MathQA and Final Retention. It fetches the pinned Qwen2.5-1.5B-Instruct backbone and upstream training splits when run. The archive includes project-trained weights and evaluation data. The public backbone and full upstream training corpora are external dependencies. Only load the router joblib from your own trusted archive.
""")
index={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in project.rglob('*') if p.is_file()}
(project/'SHA256.json').write_text(json.dumps(index,indent=2))
archive=shutil.make_archive('/kaggle/working/Advanced_LLM_Project','zip',project.parent,project.name)
import zipfile
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print('ARCHIVE VERIFIED',archive,'with',len(summary),'score rows',flush=True)

