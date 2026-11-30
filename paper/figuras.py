"""Regenera las cinco figuras vectoriales utilizadas en el manuscrito."""
from pathlib import Path
import argparse

import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import MaxNLocator

from verificar import EVIDENCE, HORIZONS, ROOT, SEEDS, verify

TEAL = '#166d78'
ORANGE = '#b5702c'
BLUE = '#3765a0'
PURPLE = '#73588f'
MODELS = {
    'lstm_matched': ('LSTM', '#225398', (0, (4, 2)), 's'),
    'ssl_transformer': ('Compact Transformer', '#b84d10', '-', 'o'),
}

def workflow(output, source):
    with np.load(source, allow_pickle=False) as archive:
        raw, normalized = archive['raw_window'], archive['normalized_window']
        z, h = archive['compact_latent'], archive['compact_context']
    fig=plt.figure(figsize=(7.16,4.05));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,7.16);ax.set_ylim(0,4.05);ax.axis('off')
    def box(x,y,w,hh,title,body='',face='#eef4f4',edge='#7c9699',fs=7.2):
        ax.add_patch(FancyBboxPatch((x,y),w,hh,boxstyle='round,pad=0.045',fc=face,ec=edge,lw=.7))
        ax.text(x+w/2,y+hh-.13,title,ha='center',va='top',fontsize=fs,fontweight='bold',color='#213f4b')
        if body:ax.text(x+w/2,y+hh/2-.10,body,ha='center',va='center',fontsize=fs-0.3,linespacing=1.35)
    def arrow(a,b,color='#2d4751',dashed=False):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,lw=.85,color=color,
            linestyle='--' if dashed else '-'))
    ax.add_patch(FancyBboxPatch((1.22,.75),5.73,2.95,boxstyle='round,pad=.04',fc='#f4f8f5',ec='#9bb6a6',lw=.8))
    ax.text(4.08,3.80,'2  Compact waveform-to-count method',ha='center',fontsize=9,fontweight='bold',color='#213f4b')
    box(.05,1.0,1.0,2.40,'1  Input',face='#f5f8fb')
    ax.text(.55,3.03,'CI.GSC\nBHE / BHN / BHZ',ha='center',va='center',fontsize=7.4)
    for i,(ch,color) in enumerate(zip(['BHE','BHN','BHZ'],[TEAL,ORANGE,PURPLE])):
        x=.15;y=2.12-i*.39
        small=fig.add_axes([x/7.16,y/4.05,.79/7.16,.25/4.05])
        small.plot(np.arange(2400)/40+.0195,raw[i],lw=.35,color=color)
        small.set_xlim(0,60);small.axis('off');small.text(0,1.06,ch,transform=small.transAxes,fontsize=6.2,color=color)
    ax.text(.55,1.18,'60 s at 40 Hz\n$3\\times2{,}400$',ha='center',va='center',fontsize=7.2)
    box(1.38,1.18,1.12,1.75,'2.1  Preprocess')
    ax.text(1.94,2.27,'40 $\\rightarrow$ 100 Hz\nChannel-wise\nstandardization',ha='center',va='center',fontsize=7,linespacing=1.4)
    ax.text(1.94,1.32,'$3\\times6{,}000$',ha='center',fontsize=7)
    small=fig.add_axes([1.49/7.16,1.62/4.05,.9/7.16,.23/4.05])
    small.plot(np.arange(6000)/100,normalized[2],color=PURPLE,lw=.3);small.axis('off')
    box(2.71,1.18,1.12,1.75,'2.2  Convolution')
    ax.text(3.27,2.27,'3 layers; GELU\n$k=s:10,5,2$\n$600\\rightarrow120\\rightarrow60$',ha='center',va='center',fontsize=7,linespacing=1.4)
    ax.text(3.27,1.28,'$Z_t:60\\times64$',ha='center',fontsize=7)
    hm=fig.add_axes([2.84/7.16,1.45/4.05,.86/7.16,.29/4.05]);hm.imshow(z.T,aspect='auto',cmap='viridis');hm.axis('off')
    box(4.04,1.18,1.12,1.75,'2.3  Encoder','Position: $k=7,g=4$\n2 Transformer blocks\n4 heads; $d=64$\nFF = 128\n$H_t:60\\times64$')
    hm=fig.add_axes([4.17/7.16,1.35/4.05,.86/7.16,.24/4.05]);hm.imshow(h.T,aspect='auto',cmap='viridis');hm.axis('off')
    box(5.37,1.18,1.39,1.75,'2.4  Count head','Mean pool: 64\nDense + GELU: 32\nDense: 1\nSoftplus\nPoisson count loss')
    for a,b in [((1.05,2.05),(1.34,2.05)),((2.5,2.05),(2.68,2.05)),((3.83,2.05),(4.01,2.05)),((5.16,2.05),(5.34,2.05))]:arrow(a,b)
    box(2.73,3.12,1.10,.40,'Quantizer',body='',face='#f0edf5',edge=PURPLE,fs=7)
    ax.text(3.28,3.22,'2 groups $\\times$ 32 entries',ha='center',fontsize=6.4)
    box(4.05,3.12,2.67,.40,'Stage A: masked contrastive pretraining',face='#f0edf5',edge=PURPLE,fs=7)
    ax.text(5.385,3.22,'span = 3; nominal mask = 0.5; 20 negatives',ha='center',fontsize=6.4)
    arrow((3.28,2.94),(3.28,3.10),PURPLE,True);arrow((3.86,3.32),(4.02,3.32),PURPLE,True)
    arrow((4.60,2.94),(4.60,3.10),PURPLE,True)
    ax.text(4.12,.88,'Stage B / inference: no masking; separate model for each horizon',ha='center',fontsize=7.1)
    box(1.38,.12,5.38,.43,'3  Output: positive expected counts',face='#e7f0f6',edge='#8ca8ba',fs=7.4)
    ax.text(4.07,.23,'$\\hat\\mu_{1h}(t),\\ \\hat\\mu_{6h}(t),\\ \\hat\\mu_{24h}(t)$     |     future target: $[t,t+h)$',ha='center',fontsize=7)
    arrow((6.06,1.12),(6.06,.59))
    ax.text(.56,.56,'Observed\nwindow ends at $t$',ha='center',fontsize=7)
    save_figure(fig,output,'thesis_workflow',tight=True)


def timeline(output):
    fig=plt.figure(figsize=(7.16,2.55));gs=fig.add_gridspec(1,2,width_ratios=[3.8,1.7],wspace=.08)
    left=fig.add_subplot(gs[0]);right=fig.add_subplot(gs[1])
    folds=[('D1','2019-01-01','2019-02-01','2019-02-15'),('D2','2019-01-01','2019-02-15','2019-03-01'),('D3','2019-01-01','2019-03-01','2019-03-16')]
    for i,(name,start,mid,end) in enumerate(folds):
        a,b,c=map(mdates.date2num,pd.to_datetime([start,mid,end]))
        left.barh(2-i,b-a,left=a,height=.5,color=TEAL,label='Training' if i==0 else None)
        left.barh(2-i,c-b,left=b,height=.5,color='#dab66f',label='Validation' if i==0 else None)
    left.axvspan(mdates.date2num(pd.Timestamp('2019-03-16')),mdates.date2num(pd.Timestamp('2019-04-01')),
        color='#d9dfe2',hatch='///',alpha=.8,label='Previously examined')
    left.set_yticks([2,1,0],['D1','D2','D3']);left.set_ylim(-.65,2.6)
    left.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,15]));left.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    left.set_xlim(pd.Timestamp('2019-01-01'),pd.Timestamp('2019-04-01'));left.set_title('2019 development and earlier test exposure')
    left.tick_params(axis='x',rotation=30);left.grid(axis='x',alpha=.2)
    right.axvspan(pd.Timestamp('2025-01-01'),pd.Timestamp('2025-02-01'),color=BLUE,alpha=.25)
    right.axvspan(pd.Timestamp('2025-01-31'),pd.Timestamp('2025-02-01'),color='#d9dfe2',hatch='///',alpha=.7)
    right.text(.5,.67,'Independent test\nJanuary 2025',ha='center',va='center',transform=right.transAxes,fontsize=8,fontweight='bold')
    right.text(.5,.30,'4,166 origins\n96.44% retained',ha='center',transform=right.transAxes,fontsize=8)
    right.set_xlim(pd.Timestamp('2024-12-31'),pd.Timestamp('2025-02-02'));right.set_ylim(-.65,2.6);right.set_yticks([])
    right.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1,15]));right.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    right.tick_params(axis='x',rotation=30);right.set_title('Frozen checkpoints; no refitting')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=TEAL,label='Training'),Patch(color='#dab66f',label='Validation'),
        Patch(facecolor='#d9dfe2',hatch='///',label='Previously examined')],loc='lower center',ncol=3,
        frameon=False,bbox_to_anchor=(.5,.005),fontsize=7)
    fig.subplots_adjust(bottom=.31,top=.86,left=.07,right=.985,wspace=.12)
    save_figure(fig,output,'thesis_timeline',tight=True)


def learning(output, records):
    fig,axes=plt.subplots(1,4,figsize=(7.16,2.10),constrained_layout=True)
    colors=[TEAL,ORANGE,BLUE];summary=[]
    for seed,color in zip([20261109,20261110,20261111],colors):
        history=records['training'][str(seed)]['pretraining']
        axes[0].plot([r['epoch'] for r in history],[r['train_loss'] for r in history],color=color,lw=1,label=str(seed)[-2:])
        summary.append({'seed':seed,'ssl_initial':history[0]['train_loss'],'ssl_final':history[-1]['train_loss'],
            'final_perplexity':history[-1]['codebook_perplexity'],
            'mask_fraction_mean':float(np.mean([r['masked_fraction'] for r in history])),
            'valid_negative_mean':float(np.mean([r['valid_negative_fraction'] for r in history]))})
        for j,h in enumerate([1,6,24],1):
            hist=records['training'][str(seed)]['counts'][str(h)]
            a=[r['validation_mae'] for r in hist];epochs=[r['epoch'] for r in hist]
            axes[j].plot(epochs,a,color=color,lw=1)
            best=int(np.argmin(a));axes[j].scatter(epochs[best],a[best],s=13,color=color,edgecolors='white',linewidth=.35,zorder=3)
    for j,ax in enumerate(axes):
        ax.grid(alpha=.2);ax.set_xlabel('Epoch');ax.set_title('Pretraining' if j==0 else f'Count adaptation: {[1,6,24][j-1]} h')
        ax.set_ylabel('SSL loss' if j==0 else 'Validation MAE')
    axes[0].legend(title='Seed suffix',fontsize=6,title_fontsize=6,frameon=False)
    save_figure(fig,output,'thesis_training',tight=True)
    return summary


def save_figure(figure, output, name, tight=False):
    base = output / name
    options = {'bbox_inches':'tight','pad_inches':.04} if tight else {}
    figure.savefig(base.with_suffix('.pdf'), **options)
    figure.savefig(base.with_suffix('.png'), dpi=240, **options)
    plt.close(figure)


def plot_forecasts(by_horizon, output):
    figure, axes = plt.subplots(3, 2, figsize=(7.12, 4.25), sharex='col', sharey='row')
    figure.subplots_adjust(left=.113, right=.983, bottom=.129, top=.838, wspace=.10, hspace=.20)
    grid = pd.date_range('2025-01-01T00:01Z', periods=4320, freq='10min')
    assert all(data.index.isin(grid).all() for data in by_horizon.values())
    spans = [(grid[0].floor('D'), grid[-1].ceil('D')),
             (grid[0].floor('D'), grid[0].floor('D') + pd.Timedelta(days=5))]
    for row, (h, data) in enumerate(by_horizon.items()):
        data = data.reindex(grid)
        for col, axis in enumerate(axes[row]):
            axis.plot(grid, data.observed, color='#454951', alpha=.72, linewidth=.67, zorder=2)
            for model, (_, color, style, _) in MODELS.items():
                mean = data[[(model, seed) for seed in SEEDS]].mean(axis=1)
                axis.plot(grid, mean, color=color, linestyle=style, linewidth=1.10, zorder=4)
            axis.set_xlim(*spans[col])
            axis.set_ylim(bottom=0)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            axis.grid(axis='y', color='#dfe3e8', linewidth=.55)
            if col == 0:
                axis.set_ylabel(f'{h} h', weight='bold', rotation=0, labelpad=16, va='center')
                axis.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 6, 11, 16, 21, 26)))
            else:
                axis.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 2, 3, 4, 5)))
            axis.xaxis.set_major_formatter(mdates.DateFormatter('%d Jan'))
    axes[0, 0].set_title('(a) Full test period', loc='left', weight='bold')
    axes[0, 1].set_title('(b) First five days', loc='left', weight='bold')
    figure.text(.011, .485, 'Future event count', rotation=90, va='center')
    figure.supxlabel('Forecast origin (UTC), January 2025', y=.034)
    handles = [Line2D([], [], color='#454951', linewidth=1, label='Catalog count')]
    handles.extend(Line2D([], [], color=color, linestyle=style, linewidth=1.3, label=label)
                   for label, color, style, _ in MODELS.values())
    figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .98), ncol=3, frameon=False)
    save_figure(figure, output, 'thesis_lstm_compact_forecasts')


def plot_comparison(metrics, comparisons, output):
    figure, (errors, fit) = plt.subplots(1, 2, figsize=(7.12, 2.15))
    figure.subplots_adjust(left=.09, right=.968, bottom=.24, top=.72, wspace=.34)
    positions = np.arange(3)
    for axis in (errors, fit):
        axis.set_ylim(2.53, -.53)
        axis.set_yticks(positions, [f'{h} h' for h in HORIZONS])
        axis.tick_params(axis='y', length=0)
        axis.axvline(0, color='#606873', linewidth=.65, linestyle=':')
        axis.grid(axis='x', color='#dfe3e8', linewidth=.55)

    intervals = comparisons.loc[comparisons.block_days.eq(2)].set_index('horizon').loc[list(HORIZONS)]
    errors.errorbar(intervals.point, positions,
                    xerr=[intervals.point - intervals.low, intervals.high - intervals.point],
                    color=MODELS['ssl_transformer'][1], fmt='o', capsize=3, markersize=4, linewidth=1.15)
    errors.set_title('(a) Relative MAE reduction', loc='left', weight='bold')
    errors.set_xlabel('Transformer vs. LSTM (%)')
    errors.set_xticks([-15, -10, -5, 0, 5, 10, 15, 20])
    errors.set_xlim(-16, 20.5)

    for offset, (model, (label, color, _, marker)) in zip((-.13, .13), MODELS.items()):
        values = metrics.loc[model].loc[list(HORIZONS), 'r2']
        fit.scatter(values, positions + offset, color=color, marker=marker, s=21, label=label, zorder=4)
    fit.set_title(r'(b) Coefficient of determination', loc='left', weight='bold')
    fit.set_xlabel(r'$R^2$ (higher is better)')
    fit.set_xticks([-.16, -.12, -.08, -.04, 0])
    fit.set_xlim(-.17, .014)
    figure.legend(*fit.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .99),
                  ncol=2, frameon=False, handletextpad=.35)
    save_figure(figure, output, 'thesis_lstm_compact_metrics')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--salida', type=Path, default=ROOT / 'resultados/paper')
    parser.add_argument('--ventana', type=Path, default=EVIDENCE / 'ventana_workflow.npz',
                        help='Usa la ventana archivada o una regenerada con benchmark.py')
    args = parser.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,'axes.titlesize':8,
        'axes.labelsize':7.5,'xtick.labelsize':6.8,'ytick.labelsize':6.8,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    test, metrics, development, comparison, records = verify()
    workflow(args.salida, args.ventana)
    timeline(args.salida)
    learning(args.salida, records)
    plt.rcParams.update({'font.size':8.1,'axes.titlesize':8.5,'axes.labelsize':8.1,
                         'xtick.labelsize':7.1,'ytick.labelsize':7.2})
    by_horizon = {}
    for k, h in enumerate(HORIZONS):
        data = pd.DataFrame({'observed':test['observed'][:, k]},
                            index=pd.to_datetime(test['end_utc'],utc=True))
        for i, model in enumerate(MODELS):
            for j, seed in enumerate(SEEDS):
                data[model, seed] = test['predicted'][i,j,k]
        by_horizon[h] = data
    plot_forecasts(by_horizon, args.salida)
    plot_comparison(metrics, comparison, args.salida)
    metrics.to_csv(args.salida / 'metricas_test.csv')
    development.to_csv(args.salida / 'mae_desarrollo.csv', index=False)
    comparison.to_csv(args.salida / 'bootstrap_mae.csv', index=False)
    print(f'Cinco figuras y tablas generadas en {args.salida}')


if __name__ == '__main__':
    main()
