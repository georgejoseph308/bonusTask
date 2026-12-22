# Requirements: pip install pandas numpy openpyxl scikit-learn
# Put Task_Bonus.xlsx next to this script, then run: python build_model.py
# Output: Solar_Analysis_Models.xlsx (Excel calculates the formulas when opened)
import pandas as pd,numpy as np,openpyxl
from openpyxl.styles import Font,PatternFill
from openpyxl.chart import LineChart,BarChart,ScatterChart,Reference,Series
from sklearn.neural_network import MLPRegressor
src='Task_Bonus.xlsx'
m=pd.read_excel(src,'Merged'); m.columns=[c.lower() for c in m.columns]
F=['sun','lag18','sym','ae3h','sw','logp10']
m['sun']=(m.orbit_min<45).astype(int); m['lag18']=m.power_lag18; m['sym']=m.sym_h; m['ae3h']=m.ae_roll3h; m['sw']=m.sw_speed; m['logp10']=m.log_p10
d=m[['time','total_solar_power_w','split']+F].copy()
for c in F+['total_solar_power_w']: d[c]=pd.to_numeric(d[c],errors='coerce')
d=d.dropna().reset_index(drop=True)
tr,va=d.split=='Train',d.split=='Val'
X=d[F].values.astype(float);y=d.total_solar_power_w.values
mu,sd=X[tr].mean(0),X[tr].std(0);ym,ys=y[tr].mean(),y[tr].std();Z=(X-mu)/sd
res=[]
for h in (2,4,8):
    n=MLPRegressor(hidden_layer_sizes=(h,),activation='tanh',solver='lbfgs',alpha=0.01,max_iter=1500,random_state=1).fit(Z[tr],(y[tr]-ym)/ys)
    res.append((h,np.abs(n.predict(Z[va])*ys+ym-y[va]).mean(),n))
h,_,nn=min(res,key=lambda r:r[1])
wb=openpyxl.Workbook();B=Font(bold=True,color='FFFFFF');P=PatternFill('solid',fgColor='1F4E78')
def sheet(t,head=None,w=16):
    s=wb.create_sheet(t)
    if head: put(s,1,head)
    for i in range(1,20): s.column_dimensions[openpyxl.utils.get_column_letter(i)].width=w
    return s
def put(s,r,vals,head=True,c0=1,fmt=None):
    for j,v in enumerate(vals):
        c=s.cell(r,c0+j,v)
        if head:c.font=B;c.fill=P
        elif fmt:c.number_format=fmt
wb.remove(wb.active)
summ=sheet('Summary',w=28)
W=sheet('NN_Weights',['Item']+F+['bias'])
put(W,2,['mean']+list(mu),False);put(W,3,['std']+list(sd),False)
for k in range(h): put(W,4+k,[f'H{k+1}']+list(nn.coefs_[0][:,k])+[nn.intercepts_[0][k]],False)
o=4+h
put(W,o,['output_w']+list(nn.coefs_[1][:,0]),False);put(W,o+1,['output_bias',nn.intercepts_[1][0]],False);put(W,o+2,['y_mean',ym],False);put(W,o+3,['y_std',ys],False)
put(W,o+5,['Hidden size','Val MAE (W)'])
for i,r in enumerate(res):put(W,o+6+i,[r[0],float(r[1])],False)
co=sheet('Coefficients',['Model','intercept']+F)
M=sheet('Model_Data',['Time','Power','Split']+F+['Base','LinA','LinB','NN','e_Base','e_LinA','e_LinB','e_NN']+[f'H{k+1}' for k in range(h)],13)
N=len(d);L=N+1;T=int(tr.sum())+1
# LINEST returns coefficients in reverse column order
put(co,2,['LinA (orbit only)',f'=INDEX(LINEST(Model_Data!$B$2:$B${T},Model_Data!$D$2:$E${T}),1,3)',f'=INDEX(LINEST(Model_Data!$B$2:$B${T},Model_Data!$D$2:$E${T}),1,2)',f'=INDEX(LINEST(Model_Data!$B$2:$B${T},Model_Data!$D$2:$E${T}),1,1)'],False)
put(co,3,['LinB (+space weather)']+[f'=INDEX(LINEST(Model_Data!$B$2:$B${T},Model_Data!$D$2:$I${T}),1,{k})' for k in (7,6,5,4,3,2,1)],False)
cl=openpyxl.utils.get_column_letter
for i,row in enumerate(d[['time','total_solar_power_w','split']+F].itertuples(index=False),2):
    hc=[cl(18+k) for k in range(h)]
    hs=[f'=TANH('+'+'.join(f'(({cl(4+j)}{i}-NN_Weights!{cl(2+j)}$2)/NN_Weights!{cl(2+j)}$3)*NN_Weights!{cl(2+j)}${4+k}' for j in range(6))+f'+NN_Weights!$H${4+k})' for k in range(h)]
    nnf=f'=('+'+'.join(f'{hc[k]}{i}*NN_Weights!{cl(2+k)}${o}' for k in range(h))+f'+NN_Weights!$B${o+1})*NN_Weights!$B${o+3}+NN_Weights!$B${o+2}'
    vals=list(row)+[f'=E{i}',f'=Coefficients!$B$2+Coefficients!$C$2*D{i}+Coefficients!$D$2*E{i}','=Coefficients!$B$3+'+'+'.join(f'Coefficients!{cl(3+j)}$3*{cl(4+j)}{i}' for j in range(6)),nnf]+[f'=ABS({c}{i}-B{i})' for c in 'JKLM']+hs
    for j,v in enumerate(vals,1):M.cell(i,j,v)
    M.cell(i,1).number_format='dd/mm hh:mm'
rng=lambda c:f'Model_Data!${c}$2:${c}${L}'
ev=sheet('Evaluation',['Model','Scope','Rows','MAE (W)','RMSE (W)','R2'],18)
r=2;S=rng('C');Y=rng('B');U=rng('D');Sy=rng('F')
scopes=[('Test all',f'({S}="Test")'),('Test sunlit',f'({S}="Test")*({U}=1)'),('Test eclipse',f'({S}="Test")*({U}=0)'),('Val+Test storm (SYM_H<=-50)',f'({S}<>"Train")*({Sy}<=-50)'),('Val+Test quiet',f'({S}<>"Train")*({Sy}>-50)')]
for sc,c in scopes:
    for name,pc,ec in [('Base (previous orbit)','J','N'),('LinA','K','O'),('LinB','L','P'),('Neural net','M','Q')]:
        sse=f'SUMPRODUCT({c},({rng(pc)}-{Y})^2)'
        put(ev,r,[name,sc,f'=SUMPRODUCT({c}*1)',f'=IFERROR(SUMPRODUCT({c},{rng(ec)})/C{r},"n/a")',f'=IFERROR(SQRT({sse}/C{r}),"n/a")',f'=IFERROR(1-{sse}/(SUMPRODUCT({c},{Y}^2)-SUMPRODUCT({c},{Y})^2/C{r}),"n/a")'],False,fmt='0.000');ev.cell(r,3).number_format='0';r+=1
ch=BarChart();ch.title='Test MAE (W)';ch.add_data(Reference(ev,min_col=4,min_row=2,max_row=5));ch.set_categories(Reference(ev,min_col=1,min_row=2,max_row=5));ch.legend=None;ev.add_chart(ch,'H2')
lc=LineChart();lc.title='Actual vs predicted (first 8 h of Test)';lc.width=26
s0=2+int((d.split!='Test').sum())
for col in (2,10,12,13):
    s=Series(Reference(M,min_col=col,min_row=s0,max_row=s0+95),title=['Actual','Base','LinB','NN'][[2,10,12,13].index(col)]);lc.series.append(s)
ev.add_chart(lc,'H20')
# Statistics: orbit-block mean errors
st=sheet('Statistics',['Orbit','Base','LinA','LinB','NN'],16)
t=d[d.split=='Test'];blk=((t.time-pd.Timestamp('2024-05-01')).dt.total_seconds()//5400).astype(int)
for i,(b,g) in enumerate(t.groupby(blk),2):
    a,z=g.index[0]+2,g.index[-1]+2
    put(st,i,[b]+[f'=AVERAGE(Model_Data!{c}{a}:{c}{z})' for c in 'NOPQ'],False,fmt='0.000')
    st.cell(i,1).number_format='0'
e=i
put(st,1,['H0','Comparison','Mean diff (W)','95% CI ±','p (paired t)','Decision (Bonferroni 0.0167)'],c0=7)
for k,(lab,a,b) in enumerate([('Base = LinB','B','D'),('LinA = LinB','C','D'),('LinB = NN','D','E')],2):
    diff=f'({a}2:{a}{e}-{b}2:{b}{e})'
    put(st,k,['No difference in MAE',lab+' (first minus second)',f'=AVERAGE({a}2:{a}{e})-AVERAGE({b}2:{b}{e})'],False,7,'0.0000')
    for j in range(2,e+1): st.cell(j,13+k,f'={a}{j}-{b}{j}')
    x=f'{cl(13+k)}2:{cl(13+k)}{e}'
    put(st,k,[f'=_xlfn.CONFIDENCE.T(0.05,STDEV({x}),COUNT({x}))',f'=TTEST({a}2:{a}{e},{b}2:{b}{e},2,1)',f'=IF(K{k}<0.05/3,"Reject H0","Fail to reject H0")'],False,10,'0.0000')
put(st,1,['diff1','diff2','diff3'],c0=15)
# Bonus
p=m[pd.to_numeric(m.sunlit_fraction)==1].copy();p['day']=p.time.dt.day
cols=['panel1_voltage_v','panel1_current_a','panel1_power_w','panel2_voltage_v','panel2_current_a','panel2_power_w']
g=p.groupby('day')[cols].mean();g['symin']=m.groupby(m.time.dt.day).sym_h.min()
D=sheet('Daily_Sunlit',['Day']+cols+['min SYM_H','Storm day'],19)
for i,(day,row) in enumerate(g.iterrows(),2):put(D,i,[day]+list(row)+[f'=--(H{i}<=-50)'],False)
n=len(g)+1
bo=sheet('Bonus_Storm',['Measure','Storm mean','Quiet mean','Diff %','Welch p',"Cohen's d"],20)
for i,c in enumerate(cols,2):
    k=cl(i);v=f'Daily_Sunlit!{k}$2:{k}${n}';f=f'Daily_Sunlit!$I$2:$I${n}'
    ks=sorted(g.index[g.symin<=-50]);a=g.symin<=-50
    x,z=g[c][a],g[c][~a]
    sc=cl(9+i)
    for j in range(2,n+1):D[f'{sc}{j}']=f'=IF($I{j}=1,{k}{j},"")';D[f'{cl(15+i)}{j}']=f'=IF($I{j}=0,{k}{j},"")'
    q,w=f'Daily_Sunlit!{sc}2:{sc}{n}',f'Daily_Sunlit!{cl(15+i)}2:{cl(15+i)}{n}'
    put(bo,i,[c,f'=AVERAGE({q})',f'=AVERAGE({w})',f'=(B{i}-C{i})/C{i}*100',f'=TTEST({q},{w},2,3)',f'=(B{i}-C{i})/SQRT(((COUNT({q})-1)*VAR({q})+(COUNT({w})-1)*VAR({w}))/(COUNT({q})+COUNT({w})-2))'],False,fmt='0.0000')
m['orb']=((m.time-pd.Timestamp('2024-05-01')).dt.total_seconds()//5400).astype(int)
ob=m.assign(p1=m.panel1_power_w.where(m.sunlit_fraction==1),p2=m.panel2_power_w.where(m.sunlit_fraction==1)).groupby('orb')[['p1','p2','sym_h','p10']].mean().dropna()
O=sheet('Orbits',['Orbit','P1 sunlit W','P2 sunlit W','SYM_H','P10'])
for i,(k,row) in enumerate(ob.iterrows(),2):put(O,i,[k]+list(row),False)
q=len(ob)+1
put(bo,10,['Lag (hours)','r P1 vs SYM_H','r P2 vs SYM_H','r P1 vs P10','r P2 vs P10'])
for i,hrs in enumerate([0,3,6,12,24],11):
    s=int(hrs/1.5)
    put(bo,i,[hrs]+[f'=CORREL(Orbits!{a}{2+s}:{a}{q},Orbits!{b}2:{b}{q-s})' for b,a in [('D','B'),('D','C'),('E','B'),('E','C')]],False,fmt='0.000')
info=sheet('Method_Complexity',['Step','Time','Space / note'],38)
for i,v in enumerate([('Lag features','O(n)','O(n)'),('Rolling windows (width w)','O(n*w)','O(n)'),('Correlation selection (f features)','O(n*f)','O(f)'),('Linear regression (LINEST)','O(n*f^2 + f^3)','O(f^2) coefficients'),(f'Neural net training ({h} hidden, E iterations)','O(E*n*f*h)','Trained in Python (scikit-learn MLP, tanh, L-BFGS, alpha=0.01, seed 1); weights pasted in NN_Weights'),('Neural net prediction','O(n*f*h)','Excel formulas'),('Split (chronological)','Train 1-18 May, Val 19-22, Test 23-27','Scaling and fitting use Train only'),('Assumption','Space weather values known at prediction time','Nowcast, not a long-range forecast')],2):put(info,i,v,False)
put(summ,1,['Model','Test MAE (W)','Test sunlit MAE (W)','Test R2'])
for i,nm in enumerate(['Base (previous orbit)','LinA','LinB','Neural net']):
    put(summ,2+i,[nm,f'=Evaluation!D{2+i}',f'=Evaluation!D{6+i}',f'=Evaluation!F{2+i}'],False,fmt='0.000')
wb.save('Solar_Analysis_Models.xlsx')
