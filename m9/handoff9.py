"""Snapshot the queue records and publish a self-contained view of completed evidence.
Run after packfit9. No simulation, status changes, GPU use, or child termination.
Preview writes only into a new, distinct handoff directory.
"""
import argparse,gzip,hashlib,json,os,sys,time,re,subprocess
from pathlib import Path
from common9 import Z,N,sha,read
from queue9 import Q,stamp,atomic,SAVE,END
from sunrise9 import run,rows,NEXT
from morning9 import html
from nightcheck9 import verify
D=Z.parent.parent/'m9-dev'
SOURCE=['queue9.py','followon9.py','continue9.sh','handoff9.py','nightcheck9.py','sunrise9.py',
        'belief9.py','morning9.py','morning9.template.html','auditnight9.py','pairfilm9.py']
def safe(b):
    assert not re.search(rb'(?i)passw(or)?d|api[_ -]?key|access[_ -]?token|bearer |BEGIN [A-Z ]*PRIVATE KEY|gpufree[.]cn|ghp_[a-zA-Z0-9]',b)
    return b

def out(p,b):
    assert time.time()<SAVE
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+f'.{os.getpid()}.part')
    temp.write_bytes(b if isinstance(b,bytes) else b.encode())
    temp.replace(p)

def link(dst,src):
    assert src.exists()
    if not dst.is_symlink():dst.symlink_to(os.path.relpath(src,dst.parent),target_is_directory=src.is_dir())
    assert dst.resolve()==src.resolve()
def live(meta,jobs):
    tracked={meta['pid']:meta['ticks'],meta['inference']['pid']:meta['inference']['ticks']}
    tracked.update({j['pid']:j['ticks'] for j in jobs})
    groups={j['pid'] for j in jobs}
    running=[]
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            f=stat.read_text().rsplit(')',1)[1].split()
            if f[0] in ('X','Z'):continue
            pid=int(stat.parent.name)
            if tracked.get(pid)==f[19] or int(f[2]) in groups or int(f[3])==meta['session']:
                running.append(dict(pid=pid,group=int(f[2]),state=f[0]))
        except (PermissionError,ProcessLookupError,FileNotFoundError):pass
    return running

def logs(folder):
    data={};index=[]
    for prefix,p in [('logs/',Z/'logs'),('revision/logs/',Z/'revision/logs'),('m9-dev/',D)]:
        files=[p/'queue9.log',p/'eye9.log'] if p==D else sorted(p.rglob('*.log'))
        for file in files:
            k=prefix+file.relative_to(p).as_posix()
            b=safe(file.read_bytes())
            data[k]=b.decode()
            index.append(dict(source=k,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
    out(folder/'logs.json.gz',gzip.compress(json.dumps(data,ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
    out(folder/'log_index.csv',rows(index))
    return len(index)

def documentation(pg,jobs,n,cmd):
    state='队列已退出' if 'stopped' in pg else '运行中预览'
    lines=['# 夜间队列与日志',f"{state}。队列 `{pg['queue']}`，控制进程 {pg['pid']}，常驻推理进程 {pg['inference']['pid']}。北京时间 {pg['start']} 启动。服务器限时 {pg['deadline']}。",
           '[进度与接续](../progress.json) · [控制进程原始记录](supervisor_progress.json) · [队列参数](supervisor.json) · [超时和恢复测试](test.json) · [全部作业回执](jobs.json) · [进程检查](observation.json) · [下批缺项预览](next.json)',
           f"首次测试进程在保存第一条记录后由超时机制终止。第二个进程复用该记录并退出。下面按队列实际启动顺序列出 {len(jobs)} 项作业，仿真和 CPU 复核分通道，每个通道一次运行一项。",
           '| 作业 | 类型 | 进程 | 开始 | 耗时（秒） | 状态 |\n|---|---|---|---|---|---|\n'+'\n'.join(
            f"| {j['id']} | {j['lane']} | {j['pid']} | {stamp(j['start'])[5:19].replace('T',' ')} | {j.get('wall_s','—')} | {j['state']} |" for j in jobs),
           '正式组冻结前有三项开发检查退出异常。devcam 遇到 EnJade 进程互斥，原工作目录保留在服务器 interrupted。hidden 检查初次观测的时钟断言失败。windows 第一次没有对齐松手事件。修复后的 devcam2、hidden2 和 windows2 均完成。正式组没有中断或重跑。这三次异常不列入任务失败。早期重抓慢放在 CPU 补渲染中断后接续，已核对时间和帧数，没有重新启动物理回合。',
           f"[日志索引](log_index.csv) 对应 [全部 {n} 份文本日志](logs.json.gz)。解压后为路径到原始 UTF-8 文本的 JSON 映射，哈希按还原后的 UTF-8 字节计算。以 logs/ 和 revision/logs/ 开头的路径相对于本次结果根目录。m9-dev/ 相对于工程根目录。",
           f"下批先查 `{cmd['missing'][0][0]}`，首个缺项为 `{cmd['missing'][0][1]}`。预览没有启动仿真。命令见[晨报](../morning_report.md)。",
           '在仓库根目录运行以下命令，校验退出记录、时间、单通道执行、就绪标记、补充执行时钟和日志。',
           '~~~bash\npython -B m9/nightcheck9.py\n~~~']
    return '\n\n'.join(lines)+'\n'

def capture(root,final):
    folder=root/'night'
    folder.mkdir(exist_ok=True)
    original=safe((Z/'progress.json').read_bytes())
    pg=json.loads(original)
    meta=read(Q/'supervisor.json')
    jobs=sorted((read(f) for f in (Q/'status').glob('*.json')),key=lambda j:j['start'])
    active=live(meta,jobs)
    clock=stamp()
    if final:
        assert (Q/'ended.json').exists() and pg.get('stopped') and not pg['running']
        assert not active and not (Z/'eye.sock').exists()
        out(folder/'ended.json',safe((Q/'ended.json').read_bytes()))
    for p in [Q/'test.json',Q/'supervisor.json',Z/'post_progress.json']:
        out(folder/p.name,safe(p.read_bytes()))
    out(folder/'supervisor_progress.json',original)
    pg['manual_after_deadline']=NEXT
    if final:
        pg['resume']=NEXT
        pg['instructions']='Manual only after the Beijing deadline. post.resume is the historical queue command and has expired.'
    atomic(root/'progress.json',pg)
    safe((root/'progress.json').read_bytes())
    if final:assert sha(folder/'supervisor_progress.json')==sha(Z/'progress.json')
    atomic(folder/'jobs.json',jobs)
    safe((folder/'jobs.json').read_bytes())
    obs=dict(checked=clock,final=final,active=active,socket_alive=(Z/'eye.sock').exists(),
         source={k:sha(N/k) for k in SOURCE},snapshot=sha(root/'revision/snapshot.json'),
         progress_sha256=sha(root/'progress.json'))
    atomic(folder/'observation.json',obs)
    upcoming=subprocess.check_output([sys.executable,'-B',str(N/'followon9.py')])
    cmd=json.loads(safe(upcoming))
    atomic(folder/'next.json',cmd)
    n=logs(folder)
    out(folder/'README.md',documentation(pg,jobs,n,cmd))
    out(folder/'SHA256SUMS',''.join(sha(p)+'  '+p.name+'\n' for p in sorted(folder.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
    print('QUEUE',len(jobs),'jobs',len(active),'active',n,'logs','next',cmd['missing'][0])

def publish(label,final):
    assert label.isalnum() and time.time()<SAVE
    v=Z/'revision'
    export=v/'exports'/label
    s=read(export/'snapshot.json')
    assert s['verified_all_server_bytes']==final
    root=Z/'handoff'/label
    if final:assert (Q/'ended.json').exists() and not s['running'] and not s['issues']
    root.mkdir(exist_ok=True,parents=True)
    assert not (root/'receipt.json').exists()
    for name in ('evidence','RESULTS.md','review.html','completed_m9.json'):
        link(root/name,Z/name)
    for f in N.iterdir():
        if f.is_file() and (f.suffix in ('.md','.py','.sh','.cc') or f.name=='protocol9.json') and f.name not in ('RESULTS.md','morning_report.md','CLOSURE.md'):
            link(root/f.name,f)
    link(root/'revision',export)
    diag=root/'diagnosis';(diag/'media').mkdir(parents=True,exist_ok=True)
    for entry in sorted((Z/'dev/m91/diagnosis').iterdir()):
        if entry.is_file():link(diag/entry.name,entry)
    for source in [v/'media',v/'pair_media']:
        for f in sorted(source.iterdir()):
            if f.suffix in ('.json','.jpg','.mp4'):link(diag/'media'/f.name,f)
    capture(root,final)
    verify(root,not final)
    run(root,False)
    doc=html(root)
    out(root/'morning.html',doc)
    verify_links(root)
    if final:
        # Leave the raw revision, formal and diagnostic trees immutable.
        # These two front doors resolve relative paths inside the matching snapshot.
        prefix='handoff/'+label+'/'
        page=doc.replace('<head>','<head>\n<base href="'+prefix+'morning.html">',1)
        assert page!=doc
        md=(root/'morning_report.md').read_text(encoding='utf8')
        report=re.sub(r'\]\((?![a-z]+:|#|/)',']('+prefix,md)
        assert report!=md
        assert sha(root/'night/supervisor_progress.json')==sha(Z/'progress.json')
        out(Z/'progress.json',(root/'progress.json').read_bytes())
        out(Z/'morning.html',page)
        out(Z/'morning_report.md',report)
    files=['progress.json','night/SHA256SUMS','revision/SHA256SUMS','evidence/SHA256SUMS',
           'closure_pairs.csv','closure_summary.json','closure_belief.csv','CLOSURE.md','morning_report.md','morning.html']
    receipt=dict(at=stamp(),label=label,final=final,sha256={k:sha(root/k) for k in files},
              published={k:sha(Z/k) for k in ('morning_report.md','morning.html')} if final else {})
    atomic(root/'receipt.json',receipt)
    print('Published',root,'closed' if final else 'preview',receipt['at'])

def verify_links(root):
    items=[]
    for p in [root/'morning_report.md',root/'night/README.md']:
        items.extend((p.parent,x) for x in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf8')))
    items.extend((root,x) for x in re.findall(r'href="([^"]+)"',(root/'morning.html').read_text(encoding='utf8')))
    for folder,x in items:
        if not x.startswith(('https://','#')):assert (folder/x).is_file(),x
    print('Checked',len(items),'links')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--final',action='store_true')
    a=p.parse_args()
    publish(a.label,a.final)
