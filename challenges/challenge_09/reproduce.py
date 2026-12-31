"""Run the full offline research pipeline using this interpreter, with no credentials."""
from pathlib import Path
import sys
import os
import subprocess

HERE=Path(__file__).resolve().parent
OUT=HERE/'research'

def capture(script,*args,tag=None):
    print('Checking',tag or script,flush=True)
    result=subprocess.run([sys.executable,script+'.py',*args],cwd=HERE,
        text=True,stdout=subprocess.PIPE,env={**os.environ,"LOKY_MAX_CPU_COUNT":"1"},check=True)
    (OUT/((tag or script)+'.txt')).write_text(result.stdout)
    return result.stdout

def parity():
    from friday import candidates,history,replay,rolling,sharpe,FEE,N
    rows,news=history()
    f=candidates()['friday_overlay']
    for delay,fee in [(0,FEE),(1,2*FEE)]:
        a=rolling(f,cap=3,delay=delay,fee=fee)
        for j in range(127,N-169,170):
            s=replay(rows,news,j*12,delay=delay,fee=fee,mode="adaptive")
            assert abs(a.net[j]-s.growth)<1e-9 and abs(a.sharpe[j]-sharpe(s.returns))<1e-9
            assert a.trades[j]==len(s.trades)
        print('10/10 Friday model replays agree',delay,fee)

if __name__=='__main__':
    (OUT/'friday').mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,'test_bot.py'],cwd=HERE,check=True)
    modes=['initial','incumbent','conditional','adaptive','blend']
    result={m:capture('backtest','--mode',m,tag=m) for m in modes}
    (OUT/'comparison.txt').write_text(''.join(m+'\n'+result[m]+'\n' for m in modes))
    (OUT/'replays.txt').write_text(result['blend'])
    (OUT/'friday/replays.txt').write_text(result['adaptive'])
    for job in ['research','compare','forward_test','robustness','sensitivity','validation','supply_test',
                'friday','replicate','friday_stress','residual','decay','audit','audit_stress','blend_check','final_check','plot_results','final_plot']:
        capture(job,tag={'replicate':'replication','audit':'third_note','audit_stress':'third_stress'}.get(job))
    (OUT/'plot_results.txt').write_text('\n'.join(sorted(x.name for x in OUT.glob('*.png')))+'\n')
    parity()
