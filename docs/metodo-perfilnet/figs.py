import sys; sys.path.insert(0,'../..')
import cv2, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from argos_vision import rasgado as E, perfilnet as I
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'})
red=I.PerfilNet.cargar('../../archivosModelo/perfilnet.npz')
im=cv2.imread('/home/user/datos/fotogramasAncho1/f02100.jpg')
par=E.ParametrosRasgado(franja_curva=True)
mot,esc,g,cands=E.estaciones_candidatas(im,par,40)
perf=np.array([c[3].mean(0) for c in cands]); prob=red.predecir(perf)
# choose a station that decodes well and has rasgado labels
k=None
for i in range(len(perf)):
    r=I.decodificar(prob[i],par,0.6,4,4); e=E.ancho_de_perfil(perf[i],E.ParametrosRasgado())
    if r is not None and e is not None and i>5: k=i;break
u=np.arange(-80,81)
r=I.decodificar(prob[k],par,0.6,4,4); e=E.ancho_de_perfil(perf[k],E.ParametrosRasgado())
# fig: entrada, normalización, salidas
f,axs=plt.subplots(3,1,figsize=(9,7.3),sharex=True)
axs[0].plot(u,perf[k],'k'); axs[0].set_title('a) Perfil de brillo tal como sale de la franja'); axs[0].set_ylabel('brillo')
xn=I.normalizar(perf[k])[0]; axs[1].plot(u,xn,'k'); axs[1].set_title('b) Perfil normalizado (entrada de la red)'); axs[1].set_ylabel('sin unidades')
cols=['m','r','tab:blue']; nom=['borde','ranura','dentro']
for c in range(3): axs[2].plot(u,prob[k][c],color=cols[c],label=f'P({nom[c]})')
axs[2].axhline(0.6,color='gray',ls=':',lw=1,label='umbral 0.6')
for j,x in enumerate(r[1]): axs[2].axvline(x-80,color='m' if j in(0,5) else 'r',lw=0.8,ls='--')
axs[2].set_title(f'c) Salida de la red y líneas elegidas: W = {r[0]:.1f} mm, p = {r[2]:.1f} px'); axs[2].set_xlabel('u (px a lo largo del corte)'); axs[2].legend(fontsize=8,ncol=4,loc='upper left'); axs[2].set_ylim(-0.05,1.25)
f.tight_layout(); f.savefig('fig_salida.png',dpi=130); plt.close()
print('estaciones',len(cands),'k',k,'W red',r[0],'W rasgado',e[0])
# fig: objetivos (pseudo-etiquetas)
lin=np.array(e[1],np.float32)
Y=I.objetivos(lin[None],161)[0]
f,axs=plt.subplots(2,1,figsize=(9,4.8),sharex=True)
axs[0].plot(u,perf[k],'k'); 
for j,x in enumerate(lin): axs[0].axvline(x-80,color='m' if j in(0,5) else 'r',lw=1)
axs[0].set_title('a) Perfil y líneas que encontró el método de las estrías'); axs[0].set_ylabel('brillo')
for c in range(3): axs[1].plot(u,Y[c],color=cols[c],label=nom[c])
axs[1].set_title('b) Objetivos que la red debe aprender a producir'); axs[1].legend(fontsize=8,ncol=3); axs[1].set_xlabel('u (px)')
f.tight_layout(); f.savefig('fig_objetivos.png',dpi=130); plt.close()
# fig: aumento de datos
rng=np.random.default_rng(3)
f,axs=plt.subplots(2,3,figsize=(10,4.6),sharex=True)
for a_,ax in enumerate(axs.ravel()):
    X2,L2=(perf[k][None],lin[None]) if a_==0 else I.aumentar(perf[k][None].copy(),lin[None].copy(),rng)
    ax.plot(u,X2[0],'k',lw=1)
    for j,x in enumerate(L2[0]): ax.axvline(x-80,color='m' if j in(0,5) else 'r',lw=0.7)
    ax.set_title('original' if a_==0 else f'variación {a_}',fontsize=10); ax.tick_params(labelsize=8)
f.tight_layout(); f.savefig('fig_aumento.png',dpi=130); plt.close()
# fig: arquitectura / campo receptivo
f,ax=plt.subplots(figsize=(10,4.2))
capas=[('entrada',1),('capa 1: k=7, d=1',1),('capa 2: k=5, d=2',2),('capa 3: k=5, d=4',4),('capa 4: k=5, d=8',8),('capa 5: k=5, d=16',16),('capa 6: k=1 (salida)',1)]
yl=len(capas)-1
need={0}
sets=[{0}]
for nm,d in reversed(capas[1:]):
    k=7 if 'k=7' in nm else (1 if 'k=1' in nm else 5); h=(k-1)//2
    need={x+j*d for x in need for j in range(-h,h+1)}; sets.append(need)
sets=sets[::-1]
for i,(nm,d) in enumerate(capas):
    y=i
    ax.plot([-70,70],[y,y],color='#ccc',lw=6,solid_capstyle='butt')
    xs=sorted(sets[i]); ax.plot(xs,[y]*len(xs),'|',color='tab:blue',ms=10,mew=1.3)
    ax.text(-75,y,nm,ha='right',va='center',fontsize=9)
ax.set_xlim(-130,75); ax.set_ylim(-0.7,len(capas)-0.3); ax.set_yticks([]); ax.set_xlabel('posición relativa a la muestra de salida (muestras)')
for s in ('left','right','top'): ax.spines[s].set_visible(False)
ax.set_title(f'Muestras de cada capa que influyen en una muestra de salida: {max(sets[0])-min(sets[0])+1} en la entrada')
f.tight_layout(); f.savefig('fig_campo.png',dpi=130); plt.close()
# fig: funciones
z=np.linspace(-6,6,200)
f,axs=plt.subplots(1,2,figsize=(8,2.8))
axs[0].plot(z,np.maximum(z,0),'k'); axs[0].set_title('ReLU: max(z, 0)'); axs[0].grid(alpha=.3)
axs[1].plot(z,1/(1+np.exp(-z)),'k'); axs[1].set_title('Sigmoide: 1 / (1 + e^(−z))'); axs[1].grid(alpha=.3)
f.tight_layout(); f.savefig('fig_funciones.png',dpi=130); plt.close()
# fig: resultado
from argos_vision.visual import anotar
res=I.medir_fotograma(im,red,par)
v=anotar(im,res,None,2100,None,res.ancho_mm,50.0); cv2.imwrite('fig_resultado.png',v[0:470,0:720])
print('res',res.ancho_mm,len(res.estaciones),res.n_estaciones)
