"""Build an offline, self-contained timeline and comparison page. Videos stay external."""
from pathlib import Path
from collections import defaultdict
import json,sys,argparse,hashlib,zipfile
from summary9 import readrows,summary,TESTS,GROUPS,HERE

def num(v,places=2):
    return round(float(v),places) if v not in ('',None) else None

def compact(r,keys,d=2):
    return [num(r.get(k),d) for k in keys.split()]

def triplet(row):return '/'.join(row[k] for k in ('test','key','group'))

def labels(row):
    if row['passed']=='1':return ['整轮通过']
    tags=[]
    def add(label):tags.append(label)
    if not row['first']:add('未闭合首抓')
    if row['first']=='0':add('首抓夹空')
    if row['first']!=row['est_first']:add('首抓误判')
    if row['rescan']=='0':add('无重抓点')
    if row['second']=='0':add('重抓夹空')
    if row['second']!=row['est_second']:add('重抓误判')
    f=row['failure']
    if 'unreachable' in f:add('逆解失败')
    if 'infeasible' in f:add('推演首步不可行')
    if 'speed' in f:add('速度超限')
    if 'limit' in f:add('限位')
    if int(row['hit_pairs']):add('相交')
    if int(row['penetration']):add('穿透')
    for j,label in enumerate(['S0','S1','S2']):
        if row[label+'_target']=='0':add(label+' 覆盖')
        if row[label+'_stable']=='0':add(label+' 未落稳')
        if int(row[label+'_face'] or 0):add('头面覆盖')
        if label in f and any(label+' '+z+' exposure' in f for z in ['other_calf','right_thigh','left_thigh','trunk']):add(label+' 误露')
    return tags or ['未完成']

def render(folder,output,partial=False):
    meta=json.loads((folder/'freeze.json').read_text('utf-8'))
    stats,pairs=summary(folder,partial)
    assert stats==json.loads((folder/'summary.json').read_text('utf-8'))
    phase=[]
    rows={}
    placements={a['id']:[a['x_mm'],a['y_mm'],a['yaw_deg'],a['seed']] for a in meta['seeds']}
    with zipfile.ZipFile(folder/'witness.zip') as z:
        for e in readrows(folder/'episodes.csv'):
            name=triplet(e)
            w=json.loads(z.read(name+'/witness.json'))
            u={k:num(e.get(k),3) for k in ['first','est_first','rescan','second','est_second','passed',
                'S0_pct','S1_pct','S2_pct','S1_tick','S2_tick','S1_safe','S2_safe','last_tick','first_hit',
                'trigger_tick','release_tick','truth_trigger_tick','distinct_checks','issued','network',
                'corrected','mppi','fallback','fatal','through_tick','wall_s','push_ticks']}
            u.update(tags=labels(e),frames=[],actions={},shots={},grips=[],checks={},marks=[])
            for k,label in [('closes','闭合'),('releases','松手')]:
                for i,v in enumerate(w[k]):u['marks'].append([v['tick'],['首次','再次'][i]+label])
            for label,record in w['states'].items():u['marks'].append([record['tick'],label])
            for k in ['S1','S2']:
                u[k+'_loss']=compact(e,' '.join(k+'_'+j+'_pct' for j in
                                  ['other_calf','right_thigh','left_thigh','trunk']))
            if w['push']['initiated']:
                trace=w['push']['trace']
                u['marks'].extend([[trace[0]['tick']-1,'扰动开始'],[trace[-1]['tick'],'扰动结束']])
            u['marks'].append([u['last_tick'],'终点'])
            rows[name]=u
    for r in readrows(folder/'timeline.csv.gz'):
        s=rows[triplet(r)]
        if r['phase'] not in phase:phase.append(r['phase'])
        assert int(r['tick'])==1440+len(s['frames'])*5
        s['frames'].append([phase.index(r['phase']),int(r['truth_count']),int(r['used_count']) if r['used_count'] else None,
            int(r['actual_pins']),int(r['belief_pins']),round(float(r['tip_x_mm']),1),round(float(r['gap_mm']),1),
            int(r['collisions_last_step'])])
    for r in readrows(folder/'actions.csv.gz'):
        s=rows[triplet(r)]
        s['actions'][r['tick']]=[int(r[k]) for k in ('issued','corrected','fallback','fatal')]+compact(r,
             'prior_x_mm prior_y_mm prior_z_mm issue_x_mm issue_y_mm issue_z_mm correction_mm next_mm cycle_ms',4)+[
             r['phase'],int(r['cursor'])]
    for r in readrows(folder/'observations.csv.gz'):
        rows[triplet(r)]['shots'][r['tick']]=compact(r,'raw_mm used_mm render_ms vision_ms geometry_ms',3)
    for r in readrows(folder/'grips.csv'):
        rows[triplet(r)]['grips'].append(compact(r,'grasp edge close_tick actual estimated close_mid_mm close_normal_deg '
            'true_depth_minus_mm true_depth_plus_mm est_depth_minus_mm est_depth_plus_mm blocked_on_truth during_entry_hit',3))
    for r in readrows(folder/'spread_checks.csv'):
        rows[triplet(r)]['checks'][r['tick']]=[int(r['trigger']),int(r['truth_trigger'])]
    effects={}
    if (folder/'impact.csv').exists():
        for r in readrows(folder/'impact.csv'):
            effects[r['key']+'/'+r['group']]=[r['status']]+compact(r,
              'peak_hem_mm hem_extra_z_mm held_gt10_s above_at_cut mae_calf_pp peak_hand_mm extra_pred_mm change',3)
    files={}
    for path in sorted((folder/'media').glob('*.mp4')):
        f=json.loads(path.with_suffix('.json').read_text('utf8'))
        assert f['video']['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
        if 'end_ticks' not in f:continue
        assert all(f['condition']+'/'+f['case']+'/'+g in rows for g in GROUPS)
        files[f['condition']+'/'+f['case']]=dict(name=path.name,slow=(path.parent/(path.stem+'_close.mp4')).exists(),
            observation=(path.parent/(path.stem+'_observation.mp4')).exists(),
            reclose=(path.parent/(path.stem+'_reclose.mp4')).exists(),
            edge=(path.parent/(path.stem+'_edge.mp4')).exists())
    data=dict(stats=stats,placement=placements,files=files,partial=partial,phase=phase,rows=rows,effects=effects,
        alignment=(folder/'alignment.png').exists(),contact=('normal/m9_10' in files and (folder/'contact/section.jpg').exists()),
        outcomes={'/'.join([r['test'],r['key'],r['pair']]):[r['outcome'],r['neither_net']] for r in pairs})
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    template=(HERE/'review9.template.html').read_text(encoding='utf8')
    assert template.count('@@DATA@@')==1
    output.write_text(template.replace('@@DATA@@',raw),encoding='utf-8',newline='\n')
    print(output,len(rows),'episodes',len(files),'films',len(pairs),'pairs',output.stat().st_size,'bytes')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('folder',nargs='?',type=Path,default=HERE/'evidence')
    a.add_argument('--out',type=Path,default=HERE/'review.html')
    a.add_argument('--partial',action='store_true')
    opt=a.parse_args()
    render(opt.folder,opt.out,opt.partial)
