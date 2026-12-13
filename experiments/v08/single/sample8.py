import csv,sys,time,subprocess,re,pathlib
path=pathlib.Path(sys.argv[1])
out=csv.writer(sys.stdout)
out.writerow(['stamp_ns','elapsed_ms','util0','util1','mib0','mib1','temp0','temp1'])
for _ in range(2000):
    if path.exists() and path.read_text().endswith('done\n'):break
    t=time.time_ns()
    s=subprocess.check_output(['npu-smi','info'],text=True,timeout=15)
    end=time.time_ns()
    rows=re.findall(r'\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536',s)
    temp=re.findall(r'\s(\d+)\s+0\s*/\s*0\s+\|',s)
    if len(rows)==2:
        out.writerow([(t+end)//2,round((end-t)/1e6,1),rows[0][0],rows[1][0],rows[0][1],rows[1][1],*(temp[:2] if len(temp)>1 else [-1,-1])])
        sys.stdout.flush()
    time.sleep(.25)
