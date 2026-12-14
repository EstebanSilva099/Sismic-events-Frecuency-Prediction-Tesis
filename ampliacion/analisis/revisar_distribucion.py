"""Visualizar objetivos de desarrollo sin explorar las etiquetas del test."""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'src'))
from comun import ROOT, project_path, read_json, write_json, sha256
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'resultados/.matplotlib_ampliacion'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(run):
    run = Path(run).resolve()
    config = read_json(run/'configuracion_utilizada.json')
    data = project_path(config['dataset_dir'])
    windows = pd.read_csv(data/'ventanas.csv').set_index('window_id')
    fold = config['folds'][-1]
    partition = pd.read_csv(run/f'particiones_{fold}.csv')
    if not partition.split.isin(['train','validation']).all() or partition.window_id.duplicated().any():
        raise ValueError('La auditoria solo acepta particiones de desarrollo sin duplicados')
    frame = partition.merge(windows[[f'n_{h}h' for h in config['horizons_hours']]],
                             left_on='window_id',right_index=True,validate='one_to_one')
    if len(frame)!=len(partition):
        raise ValueError('Ventanas de particion ausentes en la base')
    output = run/'graficas'
    output.mkdir(exist_ok=True)
    fig,axes = plt.subplots(len(config['horizons_hours']),1,figsize=(11,3.0*len(config['horizons_hours'])),squeeze=False)
    records = []
    for ax,h in zip(axes.flat,config['horizons_hours']):
        maximum = int(frame[f'n_{h}h'].max())
        bins = np.arange(maximum+2)-.5
        for split,label,color,style in [('train','Entrenamiento','#247b87','-'),('validation','Validacion','#c47b29','--')]:
            y = frame[frame.split==split][f'n_{h}h'].to_numpy(float)
            ax.hist(y,bins=bins,weights=np.full(len(y),100/len(y)),histtype='step',linewidth=1.7,
                    linestyle=style,color=color,label=f'{label}: n={len(y):,}, media={y.mean():.2f}')
            records.append({'horizon_hours':h,'split':split,'n':len(y),'mean':float(y.mean()),
                'minimum':int(y.min()),'maximum':int(y.max()),'zero_fraction':float((y==0).mean())})
        ax.set(xlabel=f'Terremotos en las siguientes {h} h',ylabel='Ventanas (%)',title=f'Horizonte {h} h')
        ax.set_xlim(-.5,maximum+.5)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=9)
    fig.suptitle(('Prueba tecnica reducida: ' if config.get('smoke') else '')+'Distribucion de objetivos: '+fold)
    fig.tight_layout()
    fig.savefig(output/'distribucion_train_validacion.png',dpi=170)
    fig.savefig(output/'distribucion_train_validacion.pdf')
    plt.close(fig)
    write_json(run/'revision_distribucion.json',{'fold':fold,'statistics':records,'test_labels_examined':False,
        'window_table_sha256':sha256(data/'ventanas.csv'),'partition_sha256':sha256(run/f'particiones_{fold}.csv'),
        'qualification':'Observar representatividad y cambios, sin forzar igualdad de distribuciones.'})
    print('Distribuciones de desarrollo guardadas; test no examinado.')

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    main(parser.parse_args().run)
