"""Ventanas causales de waveform; el constructor de entradas no recibe catalogo."""
import numpy as np
from scipy.signal import resample_poly


def prepare_halves(samples):
    """ENZ 40 Hz -> dos mitades ZNE 100 Hz, normalizadas por separado."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (3,2400) or not np.isfinite(x).all():
        raise ValueError('Se esperan ventanas completas [N,3,2400] a 40 Hz')
    x = x[:,[2,1,0]].reshape(len(x),3,2,1200).transpose(0,2,1,3).reshape(-1,3,1200)
    # Retirar DC antes del FIR evita bordes artificiales al extender con ceros.
    x = x-x.mean(-1,keepdims=True)
    x = resample_poly(x,5,2,axis=-1,window=('kaiser',5.),padtype='constant',cval=0)
    x -= x.mean(-1,keepdims=True)
    scale = x.std(-1,keepdims=True)
    scale = np.where(scale == 0,1.,scale)
    return (x/(scale+1e-10)).astype(np.float32)


def history_indices(grid_times, origins, minutes, stride_minutes=5):
    times = np.asarray(grid_times,dtype=np.int64)
    origins = np.asarray(origins,dtype=np.int64)
    if not len(times) or (np.diff(times)<=0).any(): raise ValueError('Malla incompatible')
    length = max(1,int(minutes)//stride_minutes)
    if minutes and minutes % stride_minutes:
        raise ValueError('Historia incompatible con la malla')
    wanted = origins[:,None]-np.arange(length-1,-1,-1)[None,:]*stride_minutes*60*10**9
    positions = np.searchsorted(times,wanted)
    safe = np.minimum(positions,len(times)-1)
    visible = (positions<len(times)) & (times[safe]==wanted)
    if not visible[:,-1].all():
        raise ValueError('Falta la ventana actual; no puede rellenarse con informacion futura')
    return safe,visible


def sequence_history(grid_times, features, origins, minutes, stride_minutes=5):
    features = np.asarray(features,dtype=np.float32)
    if features.shape != (len(grid_times),480) or not np.isfinite(features).all(): raise ValueError('Embeddings incompatibles')
    safe,visible=history_indices(grid_times,origins,minutes,stride_minutes)
    result = np.zeros((*safe.shape,481),np.float32)
    result[...,:480] = np.where(visible[...,None],features[safe],0.)
    result[...,480] = visible
    return result


class TrainScaler:
    def fit(self,x):
        visible=x[...,480]>0
        values=x[...,:480][visible]
        if not len(values): raise ValueError('Entrenamiento sin ventanas reales')
        self.mean=values.mean(0).astype(np.float32)
        self.scale=np.maximum(values.std(0),1e-3).astype(np.float32)
        return self

    def transform(self,x):
        result=np.array(x,dtype=np.float32,copy=True)
        values=(result[...,:480]-self.mean)/self.scale
        result[...,:480]=np.where((result[...,480]>0)[...,None],np.clip(values,-5,5),0.)
        if not np.isfinite(result).all(): raise ValueError('Escalado no finito')
        return result

    def to_dict(self): return {'mean':self.mean.tolist(),'scale':self.scale.tolist()}

    @classmethod
    def from_dict(cls,values):
        instance=cls();instance.mean=np.array(values['mean'],np.float32);instance.scale=np.array(values['scale'],np.float32)
        return instance
