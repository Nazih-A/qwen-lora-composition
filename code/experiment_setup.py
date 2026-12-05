from pathlib import Path
import json, hashlib, re, sys, subprocess, time, os, gc, math
from collections import Counter
from contextlib import nullcontext
from importlib import metadata, util
import numpy as np
import pandas as pd
ROOT=Path('/kaggle/input')
OUT=Path('/kaggle/working/Advanced_LLM/code/scoring')
OUT.mkdir(parents=True,exist_ok=True)
def locate(pattern):
    hits=list(ROOT.rglob(pattern))
    assert len(hits)==1,(pattern,hits)
    return hits[0]
def save(name,obj):
    path=OUT/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)
manifest=locate('benchmark_manifest_ad7f99506e67.json')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='ad7f99506e6752ecef776b6587dbd0f87b0df04d92cf0c8f2f316adf0f71bd3a'
data=json.loads(manifest.read_text())
bundle=locate('composition_pilot/merge_report.json').parent
joint=locate('joint_math_code/training_report.json').parent
report=json.loads((joint/'training_report.json').read_text())
assert hashlib.sha256((joint/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()==report['weight_sha256']
methods=['base','math','code','equal_weight','cat','joint_math_code']
adapters={m:(joint/'adapter' if m=='joint_math_code' else bundle/m) for m in methods[1:]}
if util.find_spec('bitsandbytes') is None: subprocess.check_call([sys.executable,'-m','pip','install','bitsandbytes'])
try:
    if metadata.version('torchao')=='0.10.0': subprocess.check_call([sys.executable,'-m','pip','uninstall','-y','torchao'])
except metadata.PackageNotFoundError: pass
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset
from huggingface_hub import snapshot_download
snapshot=snapshot_download(data['model'],revision=data['model_revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])
tok=AutoTokenizer.from_pretrained(snapshot)
tok.padding_side='left'
tok.pad_token=tok.eos_token
WORKER="import sys,json,os,resource,signal,ctypes,errno,ast,importlib\nrequest=json.load(sys.stdin)\nfor module in ('typing','math','cmath','re','itertools','functools','collections','collections.abc','statistics','string','heapq','bisect','operator','fractions','decimal','random','copy','hashlib','struct','array','numbers','datetime','inspect','dataclasses','enum','unicodedata','base64','builtins'):\n    importlib.import_module(module)\nlib=ctypes.CDLL('libseccomp.so.2')\nlib.seccomp_init.argtypes=[ctypes.c_uint32]\nlib.seccomp_init.restype=ctypes.c_void_p\nlib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]\nlib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]\nlib.seccomp_load.argtypes=[ctypes.c_void_p]\nctx=lib.seccomp_init(0x50000|errno.EPERM)\nfor name in 'brk mmap munmap mremap mprotect madvise futex clock_gettime getrandom gettimeofday rt_sigreturn exit exit_group'.split():\n    number=lib.seccomp_syscall_resolve_name(name.encode())\n    if number>=0 and lib.seccomp_rule_add(ctx,0x7fff0000,number,0)!=0: sys.exit(80)\nresource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))\nresource.setrlimit(resource.RLIMIT_CPU,(3,4))\nresource.setrlimit(resource.RLIMIT_CORE,(0,0))\nif lib.seccomp_load(ctx)!=0: sys.exit(80)\ntry:\n    ns={'__name__':'__candidate__'}\n    exec(request['program'],ns)\n    exec(request['test'],ns)\n    ns['check'](ns[request['entry']])\nexcept AssertionError: os._exit(10)\nexcept (PermissionError,ModuleNotFoundError): os._exit(12)\nexcept BaseException: os._exit(11)\nos._exit(0)\n"

import tempfile
runner=OUT/'isolated_test_runner.py'
runner.write_text(WORKER)
def check(program,row):
    packet=json.dumps(dict(program=program,test=row['test'],entry=row['entry_point']))
    try:
        with tempfile.TemporaryDirectory() as cwd:
            run=subprocess.run([sys.executable,'-I',str(runner)],input=packet,text=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,cwd=cwd,env={'LC_ALL':'C.UTF-8'},timeout=8)
    except subprocess.TimeoutExpired: return 'timeout'
    if run.returncode==80: raise RuntimeError('Sandbox initialization failed')
    return {0:'passed',10:'assertion_failure',11:'python_error',12:'unsupported_operation'}.get(run.returncode,'runtime_limit')
def candidate(text,row):
    blocks=re.findall(r'(?:\x60){3}(?:python|py)?[ \t]*\n(.*?)(?:\x60){3}',text,re.S)
    return blocks[0].strip() if blocks else text.strip()

prompts={'GSM8K':'\n\nSolve this problem. Explain briefly, then finish with a line containing FINAL: followed by only the numeric answer.','HumanEval':'Implement the specified Python function. Return the complete function definition with required imports inside one Python code block.\n\n'}
def score_math(answer,target):
    numbers=re.findall(r'^\s*FINAL:\s*([-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$',answer,re.M)
    if not numbers: return False,'format_error'
    correct=math.isclose(float(numbers[-1].replace(',','')),target,rel_tol=0,abs_tol=1e-6)
    return correct,'correct' if correct else 'wrong_answer'
def test_spec(value):
    return dict(entry_point='answer',test=f'def check(value):\n    import math\n    assert type(value) in (float,int) and math.isclose(value,{float(value)!r},rel_tol=1e-4,abs_tol=1e-4)')
assert check('answer=3*7',test_spec(21))=='passed'
assert check('answer=20',test_spec(21))=='assertion_failure'

