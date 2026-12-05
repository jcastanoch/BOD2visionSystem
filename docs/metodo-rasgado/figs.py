import sys; sys.path.insert(0,'../..')
import cv2, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from argos_vision import rasgado as E
par=E.ParametrosRasgado()
im=cv2.imread('/home/user/datos/fotogramasAncho1/f02100.jpg')
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'})
# --- preparación
g=cv2.cvtColor(cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY).astype(np.float32)
H,W=g.shape; util=E._franjas_utiles(g); x0,y0,x1,y1=par.zona_texto; util[int(y0*H):int(y1*H),int(x0*W):int(x1*W)]=False
cx,cy=par.boquilla[0]*W,par.boquilla[1]*H
rgb=cv2.cvtColor(cv2.resize(im,(960,540)),cv2.COLOR_BGR2RGB)
f,ax=plt.subplots(figsize=(9,5.1)); ax.imshow(rgb)
ov=np.zeros((H,W,4)); ov[~util]=[1,0,0,0.35]; ax.imshow(ov)
for r in (par.radio_min,par.radio_max): ax.add_patch(plt.Circle((cx,cy),r,fill=False,color='yellow',lw=1.5,ls='--'))
ax.plot(cx,cy,'m+',ms=14,mew=2)
marg=par.radio_max+par.semiancho_perfil+24
ax.add_patch(plt.Rectangle((max(cx-marg,0),max(cy-marg,0)),min(cx+marg,W)-max(cx-marg,0)-1,min(cy+marg,H)-max(cy-marg,0)-1,fill=False,color='cyan',lw=2))
ax.set_axis_off(); f.tight_layout(); f.savefig('fig1_preparacion.png',dpi=130); plt.close()
# --- valles y rasgado en el recorte
rx0,ry0=int(max(cx-marg,0)),int(max(cy-marg,0)); rx1,ry1=int(min(cx+marg,W)),int(min(cy+marg,H))
gc=g[ry0:ry1,rx0:rx1]; uc=util[ry0:ry1,rx0:rx1]
R=E._valles(gc,par.sigma_valle); R=np.clip(R/(np.percentile(R[uc],99)+1e-6),0,1)
coh,ang=E._tensor(R); m,_=E.mapa_rasgado(gc,uc,par)
f,axs=plt.subplots(1,3,figsize=(12,4.3))
axs[0].imshow(gc,cmap='gray'); axs[0].set_title('a) Gris (recorte)')
axs[1].imshow(R,cmap='magma'); axs[1].set_title('b) Valles $R$ (hessiana)')
axs[2].imshow(m,cmap='viridis',vmin=0,vmax=1); axs[2].set_title('c) Rasgado $m$ y dirección normal')
yy,xx=np.mgrid[10:gc.shape[0]:22,10:gc.shape[1]:22]; sel=m[yy,xx]>par.umbral_rasgado
a=ang[yy,xx]; axs[2].quiver(xx[sel],yy[sel],np.cos(a[sel]),np.sin(a[sel]),color='white',angles='xy',scale=25,headwidth=2,pivot='mid')
for x in axs: x.set_axis_off()
f.tight_layout(); f.savefig('fig2_mapas.png',dpi=130); plt.close()
# --- estaciones
ys,xs=np.mgrid[0:H:par.malla_px,0:W:par.malla_px]; r=np.hypot(xs-cx,ys-cy)
anillo=(xs>=rx0)&(xs<rx1)&(ys>=ry0)&(ys<ry1)&(r>par.radio_min)&(r<par.radio_max)
mm=np.zeros_like(r); mm[anillo]=m[ys[anillo]-ry0,xs[anillo]-rx0]
cand=anillo&(mm>par.umbral_rasgado)
motivo,esc,_,cands=E.estaciones_candidatas(im,par)
res=E.medir_fotograma(im,par)
f,ax=plt.subplots(figsize=(9,5.1)); ax.imshow(rgb); 
ax.plot(xs[anillo&~cand],ys[anillo&~cand],'.',color='gray',ms=4,label='en el anillo, sin rasgado')
kp={c[0] for c in cands}
cx_=[(x,y) for x,y in zip(xs[cand],ys[cand]) if (x,y) not in kp]
if cx_: ax.plot(*zip(*cx_),'x',color='orange',ms=6,mew=1.5,label='descartada por dirección')
ok={e.punto for e in res.estaciones}
k1=[c[0] for c in cands if c[0] not in ok]; 
if k1: ax.plot(*zip(*k1),'o',mfc='none',color='red',ms=6,label='candidata que no pasó las pruebas')
ax.plot(*zip(*ok),'o',color='lime',ms=5,label='estación en el consenso')
ax.set_xlim(cx-170,cx+300); ax.set_ylim(cy+150,cy-170); ax.legend(loc='upper right',fontsize=9); ax.set_axis_off()
f.tight_layout(); f.savefig('fig3_estaciones.png',dpi=130); plt.close()
# --- una franja y su perfil
e=res.estaciones[len(res.estaciones)//2]
c=[c for c in cands if c[0]==e.punto][0]; (x,y),nrm,us,s=c
perfil=s.mean(0); fuertes,debiles,d=E._ranuras(perfil); r_=E.ancho_de_perfil(perfil,par); w,lin,p=r_
f,axs=plt.subplots(3,1,figsize=(9,7.2),sharex=True,gridspec_kw=dict(height_ratios=[1,1.3,1.3]))
axs[0].imshow(s,cmap='gray',aspect='auto',extent=[us[0],us[-1],s.shape[0],0]); axs[0].set_ylabel('a lo largo'); axs[0].set_title('a) Franja enderezada (cada fila cruza el cordón)')
axs[1].plot(us,perfil,'k'); axs[1].plot(us,E._suave(E._suave(perfil,1),8),'b--',lw=1,label='perfil suavizado (tendencia)'); axs[1].set_ylabel('brillo'); axs[1].set_title('b) Perfil promedio $p(u)$'); axs[1].legend(fontsize=9)
axs[2].plot(us,d,'k'); axs[2].axhline(max(2.0,0.35*max(d[i] for i in E._minimos(d,0))),color='gray',ls=':',label='umbral de valle fuerte')
axs[2].plot(us[0]+np.array(debiles),d[debiles],'o',mfc='none',color='orange',label='valles débiles (candidatos a borde)')
axs[2].plot(us[0]+np.array(fuertes),d[fuertes],'v',color='red',label='valles fuertes (candidatos a ranura)')
for j,u in enumerate(lin): axs[2].axvline(us[0]+u,color='m' if j in (0,len(lin)-1) else 'r',lw=1)
axs[2].set_title(f'c) Profundidad de valle $v(u)$: bordes (magenta) y ranuras (rojo); W = {w:.1f} mm, p = {p:.1f} px'); axs[2].set_xlabel('u (px a lo largo del corte)'); axs[2].legend(fontsize=8,loc='upper left')
f.tight_layout(); f.savefig('fig4_perfil.png',dpi=130); plt.close()
from argos_vision.visual import anotar
v=anotar(im,res,None,2100,None,res.ancho_mm,50.0); cv2.imwrite('fig5_resultado.png',v[0:470,0:720])
print(res.ancho_mm,len(res.estaciones),res.n_estaciones,len(cands),w,p)
# --- Tales
f,ax=plt.subplots(figsize=(7,3.6))
for k in range(6):
    xk=k*10; ax.plot([xk,xk],[0,30],color='m' if k in(0,5) else 'r',lw=2)
ax.plot([-3,53],[3,27],'g',lw=2); ax.plot([-3,53],[15,15],'b--',lw=1.5)
ax.text(52,28,'corte oblicuo',color='g'); ax.text(52,16,'corte perpendicular',color='b')
ax.annotate('',xy=(10,31),xytext=(20,31),arrowprops=dict(arrowstyle='<->')); ax.text(12,32.3,'10 mm')
ax.text(-2,-4,'borde'); ax.text(48,-4,'borde'); ax.text(14,-4,'ranuras (rojo)')
ax.set_xlim(-6,66); ax.set_ylim(-7,36); ax.set_aspect('equal'); ax.set_axis_off()
f.tight_layout(); f.savefig('fig6_tales.png',dpi=130); plt.close()
