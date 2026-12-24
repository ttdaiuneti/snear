"""madelon, fold 5: where does the order change when the rounding is removed (norounding.py), and which choice is right?   python madelon_tie5.py   Log: madelon_tie5.log
The two sums Q are computed in rational arithmetic from the integers of the table."""
import json, os, sys, types, numpy as np
from fractions import Fraction as Fr
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import unit as U, frs3 as f
s=open(H+"/frs3.py").read(); a="np.round(np.where(s > 0, X / np.where(s > 0, s, 1.0), 0.0) * GRID) / GRID"
g=types.ModuleType("raw"); sys.modules["raw"]=g; exec(compile(s.replace(a,"np.where(s > 0, X / np.where(s > 0, s, 1.0), 0.0)"),"raw","exec"),g.__dict__); f.warm("min"); g.warm("min")
X,y,*_=U.split("madelon",5); t1=[];t2=[]; R1=f.reduce("SHARED",X,y,trace=t1); R2=g.reduce("SHARED",X,y,trace=t2)
R1=[int(v) for v in R1]; R2=[int(v) for v in R2]; k=next(i for i in range(min(len(R1),len(R2))) if R1[i]!=R2[i]); print("len",len(R1),len(R2),"first difference at step",k+1,"rounded picks",R1[k],"raw picks",R2[k],"same set",set(R1)==set(R2)); print(R1); print(R2)
# exact values from the integers of the table
A,yy=U.load("madelon"); from sklearn.model_selection import StratifiedKFold
tr=list(StratifiedKFold(5,shuffle=True,random_state=0).split(np.zeros(len(yy)),yy))[4][0]; A=A[tr]; assert (A==np.round(A)).all(); A=A.astype(np.int64); lo,hi=A.min(0),A.max(0); w=(hi-lo)
def exactQ(B):
    B=list(B); Z=(A[:,B]-lo[B])*4.0/w[B]; tot=Fr(0)
    for x in range(len(A)):
        e=np.flatnonzero(y!=y[x]); D=np.abs(Z[e]-Z[x]).max(1); m=D.min()
        if m>1+1e-9: tot+=1; continue
        best=None
        for j in np.flatnonzero(D<=m+1e-9):
            v=max(Fr(4*abs(int(A[e[j],b]-A[x,b])),int(w[b])) for b in B); best=v if best is None or v<best else best
        tot+=min(best,Fr(1))
    return tot
P=R1[:k]; q1,q2=exactQ(P+[R1[k]]),exactQ(P+[R2[k]]); print("exact Q rounded-choice",float(q1),"raw-choice",float(q2),"difference",float(q1-q2),"tie",q1==q2)
