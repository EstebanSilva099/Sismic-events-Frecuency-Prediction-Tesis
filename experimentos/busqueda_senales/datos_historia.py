"""Historia de SENIALES; no acepta catalogo ni columnas de etiquetas como entradas."""
import numpy as np
from datos_contexto import ns,HOUR

def hourly_history(windows,grid_times,features,origins,hours=24):
    origins = np.asarray(origins,dtype=np.int64)
    grid_times = np.asarray(grid_times,dtype=np.int64)
    features = np.asarray(features,dtype=np.float64)
    if features.shape!=(len(grid_times),64) or (np.diff(grid_times)<=0).any():
        raise ValueError('Embeddings o tiempos incompatibles')
    columns = [f'{m}_{c}' for m in ['std','peak_abs'] for c in ['BHE','BHN','BHZ']]
    times = ns(windows.end_exclusive_utc)
    order = np.argsort(times)
    times = times[order]
    amplitude = np.log1p(windows[columns].to_numpy(np.float64)[order])
    if not np.isfinite(features).all() or not np.isfinite(amplitude).all():
        raise ValueError('Caracteristicas no finitas')
    p = np.vstack([np.zeros((1,64)),features.cumsum(0)])
    p2 = np.vstack([np.zeros((1,64)),(features**2).cumsum(0)])
    pa = np.vstack([np.zeros((1,6)),amplitude.cumsum(0)])
    result = np.zeros((len(origins),hours,136),np.float32)
    for j in range(hours):
        a = origins-(hours-j)*HOUR
        b = a+HOUR
        lo,hi = np.searchsorted(grid_times,a,side='right'),np.searchsorted(grid_times,b,side='right')
        n = hi-lo
        mean = (p[hi]-p[lo])/np.maximum(n,1)[:,None]
        var = np.maximum((p2[hi]-p2[lo])/np.maximum(n,1)[:,None]-mean**2,0.)
        result[:,j,:64],result[:,j,64:128] = mean,np.sqrt(var)
        la,ha = np.searchsorted(times,a,side='right'),np.searchsorted(times,b,side='right')
        na = ha-la
        result[:,j,128:134] = (pa[ha]-pa[la])/np.maximum(na,1)[:,None]
        result[:,j,134],result[:,j,135] = na/60.,n/12.
    if (result[...,134:] > 1.00001).any(): raise ValueError('Cadencia o duplicados incompatibles')
    return result

class HistoryScaler:
    def fit(self,x,current):
        self.mean,self.scale = np.zeros(136,np.float32),np.ones(136,np.float32)
        for a,b,coverage in [(0,128,135),(128,134,134)]:
            visible = x[...,coverage]>0
            values = x[...,a:b][visible]
            if len(values):
                self.mean[a:b]=values.mean(0)
                self.scale[a:b]=np.maximum(values.std(0),1e-3)
        self.current_mean = current.mean(0)
        self.current_scale = np.maximum(current.std(0),1e-3)
        return self

    def transform(self,x,current):
        out = (x-self.mean)/self.scale
        out[...,:128] = np.where((x[...,135]>0)[...,None],out[...,:128],0)
        out[...,128:134] = np.where((x[...,134]>0)[...,None],out[...,128:134],0)
        return np.clip(out,-5,5).astype(np.float32),np.clip((current-self.current_mean)/self.current_scale,-5,5).astype(np.float32)

    def to_dict(self): return {k:v.tolist() for k,v in self.__dict__.items()}

    @classmethod
    def from_dict(cls,values):
        result=cls()
        result.__dict__.update({k:np.asarray(v,np.float32) for k,v in values.items()})
        return result
