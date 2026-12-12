"""G3 fixed-scaling audit / conditional GPU reruns. Does not edit the repo or Round-2 results.
Use --run only when the original Colab loader cannot be verified.
"""
import os, sys, argparse, hashlib, subprocess, json, shutil, importlib.util, tempfile
from pathlib import Path
import numpy as np
def digest(b):return hashlib.sha256(b).hexdigest()
def h(p):return digest(p.read_bytes())
def getmod(p):
    spec=importlib.util.spec_from_file_location('g3_loader',p)
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m
def patch(t):
    a='        if isinstance(frequencies, dict):'
    assert t.count(a)==1
    t=t.replace(a,'''        if frontend == "aeg_dso_asym_8ch":
            from exp_v4_aeg_dso.aeg_dso import velocity_gated_aeg_dso
            qdc = [
                np.concatenate((
                    velocity_gated_aeg_dso(bipolar[:,0:1], fs, f_h, theta, k_slip=1.5, boost_gain=5.0, alpha_max=0.08),
                    velocity_gated_aeg_dso(bipolar[:,1:2], fs, f_v, theta, k_slip=1.5, boost_gain=-1.0, alpha_max=0.08),
                ),axis=-1)
                for f_h,f_v in zip(frequencies["h"],frequencies["v"],strict=True)
            ]
        elif isinstance(frequencies, dict):''')
    a='        "code": code_identity(),'
    assert t.count(a)==1
    return t.replace(a,'''        "code": code_identity(),
        "personalized_sha256": sha256_file(Path(__file__).resolve()),
        "aeg_sha256": sha256_file(Path("exp_v4_aeg_dso/aeg_dso.py").resolve()),''')
def probe(loader,root,ns):
    from data.dataset import _extract_first_var,causal_lowpass,DSO_ASYM_FREQUENCIES_HZ,DSO_DEFAULT_THETA
    from exp_v4_aeg_dso.aeg_dso import velocity_gated_aeg_dso
    from scipy.io import loadmat
    path=root/'S1'
    def raw(f):return _extract_first_var(loadmat(path/(f+'.mat')))
    x=raw('EOG')[:,np.round(raw('ControlSignal').ravel())!=30]
    b=causal_lowpass(np.stack([x[3]-x[2],x[0]-x[1]],axis=-1).astype(np.float32),fs=256.,cutoff_hz=15.,order=2)[::4]
    q=loader.load_raw_qdc_streams(str(path),'S1',frontend='aeg_dso_asym_8ch',use_head_pose=ns,head_pose_mode='causal_decoupled' if ns else 'raw')['qdc']
    f=DSO_ASYM_FREQUENCIES_HZ
    expected=[];effects=[]
    for k in range(3):
        def obs(j,gain):
            return velocity_gated_aeg_dso(b[:,j:j+1],64.,f['hv'[j]][k],DSO_DEFAULT_THETA,k_slip=1.5,boost_gain=gain,alpha_max=.08)
        hh=obs(0,5.)
        expected.append(np.hstack([hh,obs(1,-1.)]))
        effects.append(float(np.abs(hh-obs(0,-1.)).max()))
    delta=np.abs(np.stack(q).astype(float)-np.stack(expected))
    if not np.isfinite(delta).all() or min(effects)<=0:raise RuntimeError('Probe lacks a positive control')
    return dict(maxerr_H=float(delta[:,:,0].max()),maxerr_V=float(delta[:,:,1].max()),max_boost_effect=effects,match=bool(np.allclose(q,expected,atol=1e-5,rtol=1e-6)))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=Path('/content/EOG-FS-Mamba'))
    ap.add_argument('--root',type=Path,default=Path('/content/drive/MyDrive/EOG_FS_Mamba_Final'))
    ap.add_argument('--st',type=Path,default=Path('/content/data/Dataset_Stationary'))
    ap.add_argument('--ns',type=Path,default=Path('/content/data/Dataset_NonStationary'))
    ap.add_argument('--seeds',type=int,nargs='+',default=[42,1024,2026],choices=[42,1024,2026])
    ap.add_argument('--groups',nargs='+',default=['st','ns'],choices=['st','ns'])
    ap.add_argument('--original',type=Path,help='Original archived Colab personalized script, if recovered')
    ap.add_argument('--run',action='store_true')
    a=ap.parse_args()
    repo=a.repo.resolve();sys.path.insert(0,str(repo))
    src='train_within_subject_personalized.py'
    tree=subprocess.check_output(['git','show','7f32105:'+src],cwd=repo)
    if digest(tree)!='6e2d7c25fb770e09a336c20d613d9ce9701d26d0bda01f08aa27cf93b2b3559c':raise RuntimeError('Unexpected parent source')
    orig=a.original or repo/src
    out=a.root/'results_round3_verified'
    with tempfile.TemporaryDirectory() as temp:
        script=Path(temp)/src
        script.write_text(patch(tree.decode()))
        original=getmod(orig)
        fixed=getmod(script)
        info=dict(original=h(orig),patched=h(script),aeg=h(repo/'exp_v4_aeg_dso/aeg_dso.py'),probe={})
        for g in a.groups:
            r=getattr(a,g)
            info['probe'][g]={name:probe(m,r,g=='ns') for name,m in [('original',original),('patched',fixed)]}
            if not info['probe'][g]['patched']['match']:raise RuntimeError('Gate verification failed')
        print(json.dumps(info,indent=2),flush=True)
        if not a.run:return
        import torch
        if not torch.cuda.is_available():raise RuntimeError('Select a GPU runtime')
        out.mkdir(exist_ok=True,parents=True)
        (out/'loader_check.json').write_text(json.dumps(info,indent=2))
        shutil.copy2(script,out/src)
        shutil.copy2(repo/'exp_v4_aeg_dso/aeg_dso.py',out/'aeg_dso.py')
        env=dict(os.environ,PYTHONPATH=str(repo)+os.pathsep+os.environ.get('PYTHONPATH',''))
        for s in a.seeds:
            for g in a.groups:
                ck=a.root/'results_round2_supplement/L6_calibration/tmp_manifests'/f'{g}_s{s}'
                for spec in json.loads((ck/'manifest.json').read_text())['folds'].values():
                    f=spec['checkpoint']
                    if h(ck/f['file'])!=f['sha256']:raise RuntimeError('Source checkpoint mismatch')
                for tag in ['chrono80_20_scratch','chrono80_20_pretrain','trial5fold_pretrain']:
                    folder=out/'G3_table4_oculomamba'/f'{g}_{tag}_s{s}'
                    manifest=folder/'manifest.json'
                    if manifest.exists():
                        cfg=json.loads(manifest.read_text())
                        if cfg.get('complete') and cfg.get('personalized_sha256')==h(script) and cfg.get('aeg_sha256')==info['aeg'] and (folder/cfg['metrics_csv']).exists():continue
                        raise RuntimeError(f'Protecting an existing run with unmatched metadata: {folder}')
                    folder.mkdir(parents=True,exist_ok=True)
                    cmd=[sys.executable,'-u',str(script),'--data_root',str(getattr(a,g)),'--model','fs_mamba_v2','--frontend','aeg_dso_asym_8ch','--protocol','trial_5fold' if tag.startswith('trial') else 'chrono_80_20','--ws_scale_mode','train_fixed','--val_affine_polish','--seed',str(s),'--save_dir',str(folder)]
                    if tag.endswith('pretrain'):cmd+=['--loso_ckpt_dir',str(ck)]
                    if g=='ns':cmd+=['--use_head_pose','--head_pose_mode','causal_decoupled','--hp_fusion','early']
                    with open(folder/'round3.log','a') as log:
                        print('Running',folder.name,flush=True)
                        subprocess.run(cmd,env=env,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
                    assert json.loads(manifest.read_text())['personalized_sha256']==h(script)
if __name__=='__main__':main()

