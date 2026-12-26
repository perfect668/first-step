"""Retain the complete initial frozen comparison separately after the order-independence test."""
from pathlib import Path
import json
import sys
import shutil
import zipfile
import numpy as np
from lock6 import sha,read,keep
from paired import NAMES,MODES
from summary6 import arrays,csvfile,outcome,paired
from export6 import cp,decisions,time_table,manifest


def build(root,out):
    lock = read(root/'lock.json')
    for name,expected in lock['hashes'].items():
        assert sha(root/'source'/name)==expected
    out.mkdir(exist_ok=False,parents=True)
    cp(root,out,['runs.json','lock.json','environment.txt','pretest/verification.json','pretest/zero/tests.json',
                 'pretest/solo.json','pretest/four.json','fallback_tests.json'])
    cp(root/'source',out/'online',list(lock['hashes'])+['reorder6.py','branch6.py','release6.py','summary6.py','export6.py','selftest6.py','witness6.py','film6.py','post6.sh'])
    rows,order,deltas,hashes = [],[],[],{}
    timings={s:[] for s in MODES}
    for shift,case in NAMES.items():
        cp(root/case,out/case,['pair.json','A.log','B.log'])
        meta=read(root/'media'/(case+'.json'))
        suffix='.mp4' if meta['codec_name']=='h264' else '_timeout.png'
        cp(root/'media',out/'media',[case+s for s in ('.json',suffix,'_stages.png')])
        for side in MODES:
            p=root/case/side
            dst=out/case/side
            for f in sorted(p.iterdir()):
                if f.is_file():
                    hashes[f.relative_to(root).as_posix()]=sha(f)
            stats,_=outcome(p,case,shift,side)
            timings[side].extend(read(p/'timing.json'))
            rows.append(stats)
            cp(p,dst,['result.json','config.json','condition.json','timing.json','scores.json','states.json',
                      'events.json','audit.json','support.json','windows.npz','strain.json','coverage.npz','intersections.npz'])
            with np.load(p/'masks.npz') as m:
                np.savez_compressed(dst/'masks.npz',**{k:m[k] for k in m if not k.endswith('_xyz')})
            replay=root/'diagnostics'/case/side
            if (replay/'forecast.json').is_file():
                cp(replay,dst,['forecast.json','forecast.npz'])
            if not (p/'decisions.npz').is_file():
                continue
            raw=np.load(p/'raw.npz')
            d=decisions(p,dst,{'tip':raw['tip']})
            cp(replay,dst,['reorder.npz','reorder.json'])
            r=read(replay/'reorder.json')
            chk=arrays(replay/'reorder.npz')
            assert len(chk['tick'])==stats['decisions']==r['rounds']
            order.append(dict(case=case,shift_mm=shift,**r))
            for i in np.flatnonzero(chk['source']!=chk['reordered']):
                for j in np.flatnonzero(chk['max_mm'][i].max(1)>0):
                    deltas.append(dict(case=case,shift_mm=shift,round=i,tick=d['tick'][i],phase=d['stage'][i],
                           candidate=j,max_mm=chk['max_mm'][i,j].max(),first_step_mm=chk['delta_mm'][i],
                           weight=d['weight'][i,j] if j<8 else None,new_weight=chk['weight'][i,j] if j<8 else None,
                           candidate_valid=d['error'][i,j]==0,replay_valid=chk['valid'][i,j] if j<8 else None))
            if (replay/'witness.npz').exists():
                cp(replay,dst,['witness.npz'])
        for tag in ('S1','S2'):
            fork=root/'diagnostics'/case/tag
            if (fork/'fork_pair.json').is_file():
                cp(fork,out/case/tag,['fork_pair.json','single_move.npz','choice.json'])
    keep(out/'raw_sha256.json',hashes)
    for k,r in [('results',rows),('pairs',paired(rows,root)),('timing',time_table(timings)),
                ('reorder',order),('differences',deltas)]:
        csvfile(out/(k+'.csv'),r)
    text = """# M6 首次冻结对照

这是第一次完成的五对试验记录。标准场景的 8 个预检点通过。扩大为全量换批审计后，部分候选在被分配到另一副本时顶点发生偏差。保留原始分数、控制动作、失败场景和视频，不与修正后的试验合并。

- 先看 results.csv、pairs.csv 和 timing.csv。S1 掀开覆盖率越低越好，S2 盖回越高越好。误露和覆盖都用 0 到 1 比例。初态超时没有控制决策。
- media 中为四个已启动场景的完整同步视频及所有场景的阶段图。A 在左，B 在右。+20 mm 只保留第 1440 步。
- reorder.csv 汇总逐轮换批检验，differences.csv 列出全部不一致项。每行的 first_step_mm 是该轮加权修正向量变化的范数。
- 每个 B 组目录中的 candidates.csv、commands.csv、decisions.npz、reorder.npz 记录带噪候选、无噪参考、合成复核、执行位移及换批结果。执行时没有用重排后的结果选动作。
- online 保留第一次冻结的控制程序及复核脚本。基准依赖及最终交付见同一仓库的 m6，lock.json 给出服务器原始目录，raw_sha256.json 提供原始文件校验值。

换批复查只重放已记录的关节动作，没有再执行一次 A/B 任务。forecast.npz 是初次试验的离线滚动预测。首轮另附已完成的标准组 S1、S2 事后分路，−20 mm 重建时发现零噪声预测与在线记录有偏差，停止了首轮的后续分路，全部诊断另在修正后的实验上完成。
"""
    (out/'README.md').write_text(text,encoding='utf8')
    keep(out/'sha256.json',manifest(out))
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w') as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():
                info=zipfile.ZipInfo(p.relative_to(out).as_posix(),date_time=(2026,12,26,0,0,0))
                info.create_system=3
                info.external_attr=0o100644<<16
                z.writestr(info,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    print('INITIAL',len(rows),'rows',len(deltas),'differences',archive.stat().st_size,sha(archive),flush=True)


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
